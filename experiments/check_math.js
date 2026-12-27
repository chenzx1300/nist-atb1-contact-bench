const fs = require('fs');
const katex = require(require('path').join(__dirname,'..','docs','vendor','katex','katex.min.js'));

let html = fs.readFileSync(require('path').join(__dirname,'..','docs','newton_solvers_explained.html'), 'utf8');
html = html.replace(/<script[\s\S]*?<\/script>/g, '');
const items = [];
const push = (re, display, tag) => {
  let m, r = new RegExp(re, 'gs');
  while ((m = r.exec(html)) !== null) items.push({expr: m[1], display, tag, at: m.index});
};
push('\\$\\$([\\s\\S]+?)\\$\\$', true, 'display');
push('\\\\\\[([\\s\\S]+?)\\\\\\]', true, 'bracket');
push('\\\\\\(([\\s\\S]+?)\\\\\\)', false, 'inline');

let bad = 0;
for (const it of items) {
  try {
    katex.renderToString(it.expr, {displayMode: it.display, throwOnError: true, strict: false});
  } catch (e) {
    bad++;
    console.log('ERROR', it.tag, 'at', it.at, ':', e.message.split('\n')[0]);
    console.log('   ', it.expr.slice(0, 160).replace(/\n/g, ' '));
  }
}
console.log('total math snippets:', items.length, 'errors:', bad);
