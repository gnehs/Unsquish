# How the app looks and moves

The picture is the page. A task's frame has one place, from the queue to its result, and everything
else floats over it: the toolbar above, the dock below, labels in its corners.

- **Stage.** `frame.ts` says where the frame goes: clear of the toolbar and the dock at no zoom,
  under both once zoomed. Until there is a preview it holds the input's still. Behind it are the
  input's own colors, a tiny blurred still under the page's color.
- **Dock.** One glass capsule says how far the task is and what can be done next: cancel, show the
  result, or try again. It has at most one purple button, the page's only main action.
- **Start page.** The app's icon is its own demonstration: blocks on one side of the divider, detail
  on the other. The divider follows the pointer, and dragging files over the window upscales it all.
- **Questions** say what each answer gives: the scale buttons show the size that comes out.

## Motion

What moves says where something came from or where it went. Nothing loops but a bar or ring with no
progress to show. Every line is instant when the user asks for less motion.

| Change | Motion |
|---|---|
| The start page opens | The divider draws across the icon, 1100 ms, settling softly |
| The pointer moves over the icon | The divider follows, 160 ms behind; it returns to the middle |
| Files are dragged over the window | The divider sweeps off, the icon grows 6 % on a spring |
| Tasks are added | Rows rise and fade in, 50 ms apart, at most 350 ms in all |
| Another task is selected | One selection springs to its row; the frame's colors fade in, 500 ms |
| A task's first comparison is shown | The divider draws it across the frame once, 1100 ms; a drag takes it over at once |
| A task changes state | The dock's glyph pops in; the dock stays where it is |
| Progress | The bar eases to its new value, 400 ms; numbers do not move, they change every second |
| A frame is zoomed | The toolbar's edge blurs in, 200 ms; the picture follows the fingers |
| A button is pressed | Shrinks to 0.97, a round one to 0.95, 100 ms |
| A segment is chosen | One thumb slides to it, 320 ms, settling softly |
| A question or Settings opens | Rises 10 points from 0.97 on a spring as the page dims; leaves by fading |
| A Settings tab is chosen | The panel grows or shrinks downward to the height the tab needs, 380 ms; its top and the tabs stay put |
| A menu opens or closes | Grows from and shrinks to 0.97 |

`motion.ts` has what these share: `glide` for a value that a hand can take over, `springing` for a
view that moves to a new place, `wave` for things that arrive together.
