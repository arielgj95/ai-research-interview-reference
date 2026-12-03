// Reuse repository-pinned dependencies without modifying the mathematics book.
const fs = require('fs');
const path = require('path');
const dependency = require('module').createRequire(path.resolve(__dirname, '../../tools/package.json'));
const MarkdownIt = dependency('markdown-it');
const math = dependency('@vscode/markdown-it-katex').default;
const md = new MarkdownIt({html: false, linkify: true});
md.use(math, {enableFencedBlocks: true});
function clean(t) {
  return {type:t.type,tag:t.tag,nesting:t.nesting,content:t.content,
    attrs:t.attrs||[],info:t.info,children:t.children?t.children.map(clean):null};
}
const sources=JSON.parse(fs.readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(sources.map(s=>({file:s.file,tokens:md.parse(s.text,{}).map(clean)}))));
