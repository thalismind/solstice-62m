# Coming from other image models

If you are used to SDXL, Flux, Illustrious, Anima, Krea or a similar model, most of your habits carry over, but a few
work differently. Solstice 62M is a small model with one job: a single 32×32 pixel-art sprite on a transparent
background. This checklist covers what it knows, what it leaves out and what to change in your prompts.

> **Prompts are cut at 64 tokens.** Everything after the 64th token is dropped without warning, and the
> `pixel art, 32px,` prefix that the tools add counts toward the limit. Long prompts copied from other models often
> lose their last words, which are usually the view and facing. Keep prompts to about 8 to 25 words and put what
> matters first.

**About the text encoder.** Solstice reads prompts with a T5-style text encoder, not CLIP: T5Gemma 2B, Google's
encoder-decoder version of Gemma, or Prism, a smaller encoder distilled from it. Flux, PixArt-α and PixArt-Σ, DeepFloyd
IF, Chroma and the Wan video models also use T5 encoders, so if you come from one of those, your prompts already fit.
If you come from a CLIP model such as SDXL or Illustrious, the big change is that the encoder reads sentences, not
keywords: word order and relations count, so "green slime with a blue wizard hat" and "blue slime with a green wizard
hat" draw different sprites. Write a short description, not a list of booru tags: "red crab with two raised claws and
six legs, front view", not `crab, red, claws, 1other, solo`.

## What the model includes

- [ ] **People.** Adults of all ages, from young adults to grey-bearded elders, in all kinds of clothes, jobs and
      outfits. Describe the skin tone, hair, clothes and what they hold.
- [ ] **Fantasy species and skin colours.** Elves, orcs, goblins, dwarves, demons, vampires, lizardfolk and more, with
      green, blue, purple, grey and other fantasy skin colours.
- [ ] **Creatures and animals.** Real animals, monsters, slimes, dragons, undead and robots.
- [ ] **Objects.** Weapons, armour, tools, potions, food, furniture, plants, vehicles, buildings and props.
- [ ] **Nudity.** Artistic nudity of adults, such as nude figures and figure studies. Outputs are not filtered.
- [ ] **Views and directions.** Front, side, back and three-quarter views; facing left or right; weapons and tools
      pointing in eight directions. Left and right are the viewer's.
- [ ] **Short text.** Single letters, digits, short numbers and sleep marks ("z z z"). Put them in quotes.
- [ ] **A slight lean toward fantasy and sci-fi.** Knights, wizards, monsters, potions, robots and spaceships are
      especially common. Other areas were filled in on purpose, so everyday objects, food, animals, plants, tools,
      vehicles, buildings and modern jobs and outfits are also well covered.

## What the model does not include

- [ ] **Named artists or styles.** The captions describe what is drawn, never who drew it, so artist names and
      "in the style of ..." do nothing.
- [ ] **Copyrighted characters, brands or franchises.** The model knows no character or brand names. Describe the
      look instead ("woman in a red hooded cloak with a wicker basket"), or use a
      [character LoRA](https://huggingface.co/collections/ThalisAI/solstice-loras-characters-6b22fcce621ad018fb2c5742).
- [ ] **Children.** The model was trained on adults only. The big heads of 32 px sprites are a pixel-art convention,
      not a sign of age.
- [ ] **Readable writing.** Anything longer than a short number comes out as generic, unreadable text.
- [ ] **Scenes and backgrounds.** The model draws one centred subject, or a small group that belongs together, on a
      transparent background. From a plain prompt most things come out from the side, the front or in three-quarter
      view. For isometric objects, use the
      [Isometric LoRA](https://huggingface.co/ThalisAI/solstice-isometric-lora) (houses, crates and other boxy
      things) or an isometric outline with the edge
      [ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet). They don't make isometric floor tiles.
      For full-frame scenes and backgrounds, use the
      [Scenes and Backgrounds LoRAs](https://huggingface.co/collections/ThalisAI/solstice-loras-scenes-and-backgrounds-6b22fb747d950870b33d897e);
      for tiles, use the [tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora).
- [ ] **Other sizes.** The model always draws 32×32. Two heads on top of the frozen 32 px model add other
      sizes: the [16 px head](https://huggingface.co/ThalisAI/solstice-62m-head16) draws native 16×16
      sprites straight from text (in two versions, [downscale and Atlas](usage.md#16-px-sprites)), and the experimental [64 px head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental)
      redraws the 32 px sprite at 64×64. An experimental [64 px model](https://huggingface.co/ThalisAI/solstice-62m-64px-experimental) draws 64×64
      sprites [straight from text](usage.md#64-px-sprites).
- [ ] **Explicit sexual content.** The nudity in the data is artistic, with no sex acts or explicit sexual scenes.

## What works the same

- [ ] **LoRAs.** Load them in ComfyUI or `generate.py` as you would on other models. Style and character LoRAs have
      trigger words, sliders push an effect up or down, and most LoRAs work at strengths from -1 to 1. See
      [LoRAs](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#loras).

## What works differently

- [ ] **One word order.** Subject, then colours and materials, then parts with counts, then pose, then view, then
      facing. The [prompting guide](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/docs/prompting.md) has
      examples and word lists.
- [ ] **No 75-token chunks or `BREAK`.** The whole prompt is encoded in one pass, capped at 64 tokens (see the note at
      the top).
- [ ] **No quality boilerplate.** Leave out "masterpiece", "best quality", "highly detailed", "pixel art", "sprite"
      and "8-bit". The model always draws pixel art, those words were never in its captions, and they use up the
      64-token limit.
- [ ] **Gentler prompt weights.** `generate.py` and the ComfyUI nodes read ComfyUI-style `(word)` and `(word:1.4)`,
      but weights act more gently than on CLIP models. Weights between 0.5 and 1.6 work best, and lowering a weight is
      more reliable than raising it. See [Prompt weights](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/docs/prompting.md#prompt-weights).
- [ ] **No CLIP add-ons.** Textual inversion embeddings and other CLIP-specific tricks made for SD 1.5, SDXL or their
      fine-tunes have nothing to attach to.
- [ ] **Negative prompts on the Regular model only.** The Regular model uses CFG and takes a negative prompt. The Turbo
      and Guidance models have guidance built in and take none.
- [ ] **Lowercase prompts.** The captions are lowercase and the text encoder is case-sensitive, so "Red Crab" and
      "red crab" encode differently. Capitals work, but lowercase matches the training text. Prompts are passed
      through as typed.
- [ ] **No ethnicity words.** The captions never name an ethnicity, so those words do little. Describe skin tone and
      features instead ("brown skin and black braided hair").
- [ ] **No negations.** "Without a lid" tends to draw a lid. Describe what is there.
- [ ] **Cheap seeds.** A sprite takes a fraction of a second, so draw a batch and pick the best one.
- [ ] **Quick LoRA training.** A LoRA trains in minutes, even on a small card. Train one for a character, a style or a
      palette rather than fighting the prompt: see
      [Train your own](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#train-your-own).
