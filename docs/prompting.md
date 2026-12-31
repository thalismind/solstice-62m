# Prompting guide

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](README.md).*

**Coming from SDXL, Flux, Illustrious or another model?** Start with the [checklist for users of other models](coming-from-other-models.md): prompts are natural language, not tags, and are cut at 64 tokens.

Solstice was trained on captions written by eye to one pattern, and it follows prompts written the same way far better than loose descriptions. `generate.py` wraps your text in the template `pixel art, 32px, <prompt>`, so leave out words like "pixel art", "sprite" and "icon".

**Write the parts in this order,** lowercase, with commas between them, in about 8 to 25 words:

> subject → colours and materials → parts, with counts → pose or action → view → facing or pointing

**Use lowercase.** The training captions are lowercase, and the text encoder is case-sensitive: "Red Crab" and "red crab"
give different tokens. Capitals still work, but a lowercase prompt matches what the model learned. Your prompt is passed
through as typed; nothing lowercases it for you.

```text
red crab with two raised claws and six legs, front view
steel longsword with a leather-wrapped grip and a gold crossguard, pointing up-right
woman with brown skin and black braided hair in a green hooded cloak, holding a wooden bow, standing, side view, facing right
```

**Short prompts work too.** About one training caption in seven was cut down to its subject ("red potion bottle", "a corgi", "knight"), so a bare name draws a typical version of it. Short prompts leave the colours, the view and the facing to the model; add them when they matter.

![Sixteen bare names, four seeds each, from Turbo 20-step](../images/prompting-short-d62-1224.png)

*Sixteen bare names ("knight", "slime", "house"...), seeds 42-45, nothing cherry-picked.*

## Colour words

![Six pairs of prompts that swap colours or materials, from Turbo 20-step](../images/prompting-colours-d62-1224.png)

*Six pairs that swap colours or materials, seed 42, nothing cherry-picked. Prompts: [`prompts/prompting-colours.txt`](../prompts/prompting-colours.txt).*

- **Put each colour right before the thing it colours.** "green slime with a blue wizard hat" and "blue slime with a green wizard hat" both come out as written.
- **Use plain colour words:** red, dark green, light blue, pale pink. The training captions avoid fancy names ("baby blue", "powder blue").
- **Name materials,** above all for weapons and armour: steel, iron, bronze, gold, silver, wooden, stone, brick, glass, ceramic, leather, cloth, bone, crystal.
- **Name effects and states when you want them:** glowing, on fire, frozen, broken, cracked, open, closed, empty, full.

## Views and facing directions

![One corgi in six facings and one sword in six pointing directions, from Turbo 20-step](../images/prompting-directions-d62-1224.png)

*One corgi and one sword, with only the direction words changed, seed 42, nothing cherry-picked. By eye, 12 of 12 follow the prompt. Prompts: [`prompts/prompting-directions.txt`](../prompts/prompting-directions.txt).*

| To set | Use these words |
|---|---|
| View | front view, side view, back view, three-quarter view, top view |
| Facing (characters, animals, vehicles, heads) | facing left, facing right, facing the viewer, facing away, facing front-left, facing front-right |
| Pointing (weapons, tools, arrows, signs) | pointing up, pointing down, pointing left, pointing right, pointing up-left, pointing up-right, pointing down-left, pointing down-right |
| The side a part is on | handle on the right, spout on the left, string on the left |

- **Left and right are the viewer's.** "facing left" looks toward the left edge of the sprite.
- **End with the view, then the direction:** "side view, facing left"; "three-quarter view, facing front-left"; "pointing up-right".
- **For a character that looks at you, write "front view, facing the viewer".**
- **Direction words carry real meaning.** Every sprite was also trained mirrored, with left and right swapped in its caption.
- **Use T5Gemma when the direction matters.** With Prism 60M, "facing right" is followed less reliably in longer prompts: for "grey pigeon wearing a brown detective hat and coat, standing, side view, facing right", most of 8 seeds faced left with Prism 60M and most faced right with T5Gemma-2b. Short prompts ("grey pigeon, standing, side view, facing right") mostly worked with both. `--text-encoder t5gemma-fp8` is an ungated way to get T5Gemma.

## More words that work

| To set | Use these words |
|---|---|
| Counts (up to eight) | two claws, four legs, three windows, five points |
| Pose or action | standing, walking, running, jumping, sitting, kneeling, lying down, sleeping, flying, swimming, attacking, casting a spell, holding a … |
| Expression | smiling, sad, crying, angry, surprised, scared |
| Look and genre | fantasy, medieval, gothic, sci-fi, steampunk, cyberpunk, horror, retro, rustic |
| Background and shadow | on a dark round badge, on a patch of grass, with a shadow underneath |

- **Numbers and text:** single letters and digits, repeated letters (like the "z z z" of a sleeping character) and 2-3 digit numbers were captioned in quotes, so put them in quotes ("a door with the number "12""). Longer writing was captioned only as "with text", so the model draws it as generic, unreadable text.
- **People:** say the skin, the hair, the clothes and what they hold. The captions never name an ethnicity, so those words do little.
- **People are adults.** The model was trained on adults. It covers a wide range of adult ages, from characters in their early twenties to grey-bearded elders and ancient wizards, so ask for the age you want ("an old woman with grey hair", "an elderly wizard with a long white beard").
- **Specific kinds:** give the name and a plain description ("katana with a curved steel blade and a black wrapped grip").
- **Avoid** negations ("without a lid"), brand and character names (describe the look) and whole scenes: the model draws one centred subject, or a small group that belongs together.
- **LoRAs work as usual:** style and character LoRAs have trigger words, sliders push an effect up or down, and most LoRAs work at strengths from -1 to 1. See [LoRAs](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#loras).

## Prompt weights

`generate.py` and the ComfyUI nodes read ComfyUI-style weights: `(word)` is a little stronger (×1.1), `(word:1.4)` sets a weight, `(word:0.6)` weakens it, and `\(` writes a literal bracket. `[word]` is plain text, as in ComfyUI.

- **Weights between 0.5 and 1.6 work best.** Lower values can drop an item ("green slime wearing a (wizard hat:0.6)" often loses the hat); higher values push it harder. Above about 2, sprites start to break.
- **A weight can't add something the model doesn't know how to draw.**
- **Plain prompts are unchanged:** a prompt without weights draws exactly the same sprites as before.
- The weight is applied against the prompt's own average token rather than against the empty prompt as in ComfyUI. On Solstice the empty prompt encodes to zeros and every text token is normalised, so ComfyUI's rule would have no visible effect.
- The browser playground does not read weights yet.
