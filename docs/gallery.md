# Gallery

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](README.md).*

![144 sprites from the Solstice 62M 1.0 Turbo 20-step model](../images/gallery-d62-1224-student-20-step.png)

*144 sprites from Turbo 20-step: seed 42 for every prompt, guidance 4, nothing cherry-picked or re-rolled. Prompts: [`prompts/gallery-144.txt`](../prompts/gallery-144.txt).*

[`showcase.py`](../showcase.py) draws these sheets for any checkpoint, from a file with one `Label | prompt` per line:

```sh
python showcase.py pytorch/d62-1224/student-20-step.safetensors --prompts prompts/gallery-144.txt --out gallery.png
```

<details>
<summary>The 36 fantasy subjects of the earlier releases, and their prompts</summary>

![Solstice 62M 1.0 showcase: 36 sprites from Turbo 20-step](../images/showcase-d62-1224-student-20-step.png)

`python showcase.py <checkpoint> --out sheet.png` draws this sheet (20 Euler steps, guidance 4, seed 42). `--prompts nyx` uses the older short prompts for the same subjects instead.

| Subject | Prompt |
|---|---|
| Christmas Tree | green christmas tree with a gold star on top, red and gold ornaments and a brown trunk, front view |
| Golden Crown | gold crown with five points and red gems set in the band, front view |
| Dragon Sword | steel sword with a flaming orange blade, a brown leather grip and a gold dragon-head crossguard, pointing up-right |
| Lavender Shield | round shield with lavender and white stripes, a dark iron rim and a central boss, front view |
| Haunted Armor | empty suit of dark grey scale armour with glowing green eyes inside the helmet, standing, front view |
| Mana Potion | round glass flask of glowing blue liquid with a cork stopper and a white shine on the glass, front view |
| Health Potion | round glass flask of red liquid with a cork stopper and a white shine on the glass, front view |
| Battleaxe | steel battleaxe with a curved double blade and a long wooden handle wrapped in brown leather, pointing up-right |
| Poison Dagger | short steel dagger with a dripping green blade and a black grip, pointing up-right |
| Elven Bow | curved wooden longbow with gold leaf carvings and a pale string, upright, string on the left |
| Steel Helmet | steel knight helmet with a closed visor and two white wings on the sides, three-quarter view, facing front-left |
| Golden Chalice | gold chalice with a wide cup, a thin stem and red gems around the rim, front view |
| Slime Monster | round green slime monster with two black eyes and a wide smile, a white shine on top, front view |
| Baby Dragon | young red dragon with small wings, a cream belly and short horns, sitting, three-quarter view, facing front-left |
| Shadow Wizard | elderly wizard with a long white beard, a purple robe and pointed hat, holding a wooden staff, front view |
| Skeleton Warrior | skeleton warrior with a rusty sword, a round wooden shield and a torn dark cape, standing, side view, facing left |
| Cool Cat | orange cat wearing black sunglasses, sitting, front view, facing the viewer |
| Treasure Chest | wooden treasure chest with gold bands, open and full of gold coins, three-quarter view, facing front-left |
| Crystal Ball | clear crystal ball with a purple glow inside, on a bronze stand with three feet, front view |
| Spooky Ghost | white ghost with a wavy tail, two black eyes and an open mouth, floating, front view |
| Snowy Owl | white owl with black flecks and yellow eyes, perched, front view, facing the viewer |
| Arctic Fox | white fox with a fluffy tail and dark eyes, sitting, side view, facing left |
| Retro Robot | grey boxy robot with an antenna, round blue eyes and red buttons on its chest, standing, front view |
| Jack-o'-Lantern | orange carved pumpkin with a glowing face, triangle eyes and a jagged grin, a green stem, front view |
| Ramen Bowl | white bowl of ramen with noodles, a halved egg, green onions and steam rising, front view |
| Grandfather Clock | tall wooden grandfather clock with a white clock face and a gold pendulum, front view |
| Red Armchair | red velvet armchair with rolled arms and short wooden legs, three-quarter view, facing front-left |
| Starfighter | white starfighter spaceship with a blue cockpit, red stripes and two engines, pointing up-right |
| Golden Key | gold key with a round bow and a toothed bit, diagonal, pointing down-right |
| Pink Donut | round donut with pink frosting and colourful sprinkles, front view |
| Tavern Mug | wooden mug with iron bands and a handle, full of foaming beer, side view, handle on the right |
| Spellbook | brown leather spellbook with a gold emblem on the cover and a red ribbon bookmark, closed, front view |
| Campfire | campfire with crossed brown logs, orange and yellow flames and a ring of grey stones, front view |
| Arcade Cabinet | red arcade cabinet with a glowing blue screen, a joystick and two buttons, three-quarter view, facing front-left |
| Blue Diamond | faceted blue diamond with a white shine, front view |
| Christmas Gift | gift box wrapped in gold paper with a red ribbon and a red bow on top, front view |

</details>

<details><summary>The same 144 prompts on the d62-1211 beta, for comparison</summary>

![The 144 gallery prompts on the d62-1211 beta Turbo 20-step, same seed](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/gallery-d62-1211-student-20-step.png)

</details>
