// Prints every line the professor can speak, as JSON: { lines:{key:[...]}, fixed:{...} }
// Reads the real source (index.html) so the voice renderer can never drift from the game.
const fs = require('fs'), path = require('path');
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const lines = new Function('return ({' + html.match(/const B = \{([\s\S]*?)\n  \};/)[1] + '})')();
const fixed = new Function('return (' + html.match(/const FIXED_LINES = (\{[\s\S]*?\});/)[1] + ')')();
process.stdout.write(JSON.stringify({ lines, fixed }));
