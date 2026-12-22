# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'KernelGen 中文文档'
copyright = '2025-2026, FlagOS Community'
author = 'FlagOS Community'
release = '2.3.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

master_doc = 'index'

source_suffix = '.md'

exclude_patterns = [
    'README.md',      # 排除所有子目录中的 README.md
    'README-en.md',   # 排除所有子目录中的 README.en.md
]

language = 'zh_CN'
locale_dirs = ['locale/']  # 创建 locale 目录存放翻译文件
gettext_compact = False

extensions = [
    "myst_parser",
    # "autodoc2",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx_design",
    "sphinx_copybutton",
    # "sphinxext.rediraffe",
    # disabled due to https://github.com/mgaitan/sphinxcontrib-mermaid/issues/109
    "sphinxcontrib.mermaid",
    "sphinxext.opengraph",
    "sphinx_pyscript",
    "sphinx_tippy",
    "sphinx_togglebutton",
    "sphinx_llm.txt",
]

llms_txt_description = (
    "KernelGen is an AI-powered automatic Triton kernel development platform "
    "built on the FlagOS ecosystem. It provides a fully automated workflow for "
    "operator (kernel) generation, optimization, testing, and deployment across "
    "diverse hardware platforms."
)
llms_txt_build_parallel = True

templates_path = ['_templates']
exclude_patterns = []


myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "deflist",
    "fieldlist",
    "html_admonition",
    "html_image",
    "colon_fence",
    "smartquotes",
    "replacements",
    # "linkify",
    "strikethrough",
    "substitution",
    "tasklist",
    "attrs_inline",
    "attrs_block",
]
myst_url_schemes = {
    "http": None,
    "https": None,
    "mailto": None,
    "ftp": None,
    "wiki": "https://en.wikipedia.org/wiki/{{path}}#{{fragment}}",
    "doi": "https://doi.org/{{path}}",
    "gh-pr": {
        "url": "https://github.com/executablebooks/MyST-Parser/pull/{{path}}#{{fragment}}",
        "title": "PR #{{path}}",
        "classes": ["github"],
    },
    "gh-issue": {
        "url": "https://github.com/executablebooks/MyST-Parser/issue/{{path}}#{{fragment}}",
        "title": "Issue #{{path}}",
        "classes": ["github"],
    },
    "gh-user": {
        "url": "https://github.com/{{path}}",
        "title": "@{{path}}",
        "classes": ["github"],
    },
}
myst_number_code_blocks = ["typescript"]
myst_heading_anchors = 2
myst_footnote_transition = True
myst_dmath_double_inline = True
myst_enable_checkboxes = True
myst_substitutions = {
    "role": "[role](#syntax/roles)",
    "directive": "[directive](#syntax/directives)",
}



# -- Options for sphinx-intl example

locale_dirs = ['locale/']   # po files will be created in this directory
gettext_compact = False     # optional: avoid file concatenation in sub directories.

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = 'alabaster'
# html_static_path = ['_static']

html_theme = "sphinx_book_theme"
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
html_title = ""
html_theme_options = {
    "logo": {
      "image_light": "_static/kernelgen-logo.svg",
      "image_dark": "_static/kernelgen-logo.svg",
   },
    "home_page_in_toc": True,
    "use_download_button": False,
    "repository_url": "https://github.com/flagos-ai/KernelGen",
    "use_edit_page_button": True,
    "edit_page_text": "编辑此页",
    "repository_text": "查看仓库",
    # "github_url": "https://github.com/flagos-ai/KernelGen",
    # "repository_branch": "master",
    # "path_to_docs": "docs",
    "use_repository_button": True,
    "announcement": (
        '<span class="flagos-banner-en">'
        "This documentation is available for AI agents via llms.txt. "
        "Give your agent: "
        '<code class="flagos-llms-url" id="flagos-llms-en">'
        "https://docs.flagos.io/projects/kernelgen/en/latest/llms.txt"
        "</code>"
        '<button class="flagos-copy-btn" aria-label="Copy URL">Copy</button>'
        "</span>"
        '<span class="flagos-banner-zh">'
        "本文档已支持 AI 智能体读取（llms.txt）。"
        "将以下地址告知你的智能体："
        '<code class="flagos-llms-url" id="flagos-llms-zh">'
        "https://docs.flagos.io/projects/kernelgen/zh_CN/latest/llms.txt"
        "</code>"
        '<button class="flagos-copy-btn" aria-label="复制链接">复制</button>'
        "</span>"
    ),
}
html_last_updated_fmt = ""
# OpenGraph metadata
ogp_site_url = "https://myst-parser.readthedocs.io/en/latest"
# This is the image that GitHub stores for our social media previews
ogp_image = "https://repository-images.githubusercontent.com/240151150/316bc480-cc23-11eb-96fc-4ab2f981a65d"
ogp_custom_meta_tags = [
    '<meta name="twitter:card" content="summary_large_image">',
]

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]
html_css_files = ["css/custom.css", "local.css"]
html_js_files = ['custom.js']

rediraffe_redirects = {
    "using/intro.md": "sphinx/intro.md",
    "syntax/syntax.md": "syntax/typography.md",
    "sphinx/intro.md": "intro.md",
    "using/use_api.md": "api/index.md",
    "api/index.md": "api/reference.rst",
    "api/reference.rst": "apidocs/index.md",
    "using/syntax.md": "syntax/syntax.md",
    "using/syntax-optional.md": "syntax/optional.md",
    "using/reference.md": "syntax/reference.md",
    "sphinx/reference.md": "configuration.md",
    "sphinx/index.md": "faq/index.md",
    "sphinx/use.md": "faq/index.md",
    "sphinx/faq.md": "faq/index.md",
    "explain/index.md": "develop/background.md",
}

tippy_skip_anchor_classes = ("headerlink", "sd-stretched-link", "sd-rounded-pill")
tippy_anchor_parent_selector = "article.bd-article"
tippy_rtd_urls = [
    "https://www.sphinx-doc.org/en/master",
    "https://markdown-it-py.readthedocs.io/en/latest",
]
# TODO failing
tippy_enable_wikitips = False
