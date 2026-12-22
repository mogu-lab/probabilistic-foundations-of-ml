// Jupyter Book 1 turned --- into an em dash and -- into an en dash; Jupyter Book 2 does not.
// This only touches regular text, not code or math.
const dashes = {
  name: 'dashes',
  stage: 'document',
  plugin: (_, utils) => (tree) => {
    utils.selectAll('text', tree).forEach((node) => {
      if (!node.value) return;
      node.value = node.value
        .replace(/(^|[^-])---(?!-)/g, '$1\u2014')
        .replace(/(^|[^-])--(?!-)/g, '$1\u2013');
    });
  },
};

export default { name: 'Typographic dashes', transforms: [dashes] };
