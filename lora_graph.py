"""Static CUDA Graph replay for the two teacher forwards, weighted loss and backward."""

import torch


class CapturedStep:
    """Optimizer, clipping, changing LR and RNG stay outside the graph.

    The caller must keep the model and its parameter storage fixed. Capture
    starts with grad=None so the graph writes fresh grads instead of adding.
    """

    def __init__(self, model, optimizer, predict, weights, autocast, fast_prompt=False):
        self.model, self.opt = model, optimizer
        self.predict, self.weights = predict, weights
        self.amp, self.fast_prompt = autocast, fast_prompt
        self.graph = None

    def _forward_backward(self):
        xt, t, pool, tok, mask, use_sc, x0, target = self.static
        v = self.predict(
            self.model, xt, t, pool, tok, mask, self.amp, fast_prompt=self.fast_prompt, use_sc=use_sc
        )
        loss = (self.weights(x0) * (v.float() - target) ** 2).mean()
        loss.backward()
        return loss.detach()

    def _capture(self, batch):
        self.static = tuple(x.clone(memory_format=torch.contiguous_format) for x in batch)
        stream = torch.cuda.Stream(device=batch[0].device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.opt.zero_grad(set_to_none=True)
                self._forward_backward()
        torch.cuda.current_stream().wait_stream(stream)
        self.opt.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.loss = self._forward_backward()
        self.bindings = [(p, p.grad) for g in self.opt.param_groups for p in g["params"]]
        if any(grad is None for _, grad in self.bindings):
            raise RuntimeError("captured step has unused trainable parameters")
        self.graph = graph

    def __call__(self, xt, t, pool, tok, mask, use_sc, x0, target):
        batch = (xt, t, pool, tok, mask, use_sc, x0, target)
        if not xt.is_cuda or any(x.device != xt.device or x.requires_grad for x in batch):
            raise ValueError("CUDA Graph inputs must be detached tensors on the same CUDA device")
        with torch.cuda.device(xt.device):
            if self.graph is None:
                self._capture(batch)
            else:
                for buf, x in zip(self.static, batch):
                    if buf.shape != x.shape or buf.dtype != x.dtype or buf.device != x.device:
                        raise ValueError("CUDA Graph input shape, dtype or device changed")
                    buf.copy_(x)
                # No Python autograd on replay. Keep captured .grad buffers attached.
                for p, grad in self.bindings:
                    if p.grad is not grad:
                        p.grad = grad
            self.graph.replay()
            return self.loss.clone()  # the trainer queues detached losses for later logging


class CapturedEstimate:
    """The no-grad self-conditioning pass as one CUDA graph per batch size. The next call overwrites the output."""

    def __init__(self, model, autocast):
        self.model, self.amp, self.graphs = model, autocast, {}

    @torch.no_grad()
    def __call__(self, *batch, sc=None):
        size = len(batch[0])
        if size not in self.graphs:
            static = tuple(x.clone(memory_format=torch.contiguous_format) for x in batch)
            zero = torch.zeros_like(static[0])
            stream = torch.cuda.Stream(device=batch[0].device)
            stream.wait_stream(torch.cuda.current_stream())
            # cache_enabled=False: a cast cached outside the capture would leave its kernels out of the graph
            with torch.cuda.stream(stream), torch.autocast(**{**self.amp, "cache_enabled": False}):
                for _ in range(3):
                    self.model(*static, sc=zero)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream), torch.autocast(**{**self.amp, "cache_enabled": False}):
                out = self.model(*static, sc=zero)
            self.graphs[size] = graph, static, out, zero   # the graph reads these addresses: keep all of them alive
        graph, static, out, _ = self.graphs[size]
        for buf, x in zip(static, batch):
            if buf.shape != x.shape or buf.dtype != x.dtype:
                raise ValueError("CUDA Graph input shape or dtype changed")
            buf.copy_(x)
        graph.replay()
        return out


class BlockStep:
    """--compile blocks: torch.compile each kind of transformer block once, then record whole passes as CUDA graphs.

    Compiling the whole model writes out every block visit, three times over. Here equal blocks share compiled code,
    and the recorded passes keep the launch overhead low. Validation must run in plain(), on the uncompiled blocks."""

    def __init__(self, model, optimizer, weights, autocast):
        def predict(net, xt, t, pool, tok, mask, amp, fast_prompt=False, use_sc=None):
            with torch.autocast(**{**amp, "cache_enabled": False}):
                return net(xt, t, pool, tok, mask, sc=use_sc)   # use_sc carries the finished self-conditioning input

        self.blocks = list(model.dit_blocks())
        limit = getattr(torch._dynamo.config, "recompile_limit", None)   # block kinds x batch shapes share one forward()
        if limit is not None:
            torch._dynamo.config.recompile_limit = max(limit, 64)
        for block in self.blocks:
            block.compile(fullgraph=True, dynamic=False)
        self.compiled = [block._compiled_call_impl for block in self.blocks]
        self.estimate = CapturedEstimate(model, autocast)
        self.step = CapturedStep(model, optimizer, predict, weights, autocast)

    def plain(self, on):
        for block, call in zip(self.blocks, self.compiled):
            block._compiled_call_impl = None if on else call
