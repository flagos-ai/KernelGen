<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# KernelGen Documentation

```{button-ref} getting_started/getting-started
:ref-type: myst
:color: primary
:class: sd-btn-lg sd-px-4 sd-py-2 sd-fw-bold

Getting Started
```

```{tip}
**Using KernelGen docs with AI coding assistants**

This documentation supports [llms.txt](https://llmstxt.org), a standard for making docs readable by AI tools.
Add the URL below to Cursor, Claude, Copilot, or any tool that accepts a documentation URL:

`https://docs.flagos.io/projects/kernelgen/en/latest/llms.txt`
```

::::{grid} 1 2 2 3
:gutter: 1 1 1 2

:::{grid-item-card} {octicon}`browser;1.5em;sd-mr-1` Overview
:link: KernelGen_overview/KernelGen-overview
:link-type: doc

Have a quick view of KernelGen, and also some basic concepts.

+++
[Learn more »](KernelGen_overview/KernelGen-overview)
:::

:::{grid-item-card} {octicon}`book;1.5em;sd-mr-1` KernelGen Web Platform User Guide
:link: web_user_guide/web-user-guide
:link-type: doc

Guides you how to use natural language prompts to construct operator definitions and ultimately produce a Kernel through Web Platform.

+++
[Learn more »](web_user_guide/web_user-guide)
:::

:::{grid-item-card} {octicon}`book;1.5em;sd-mr-1` KernelGen MCP User Guide
:link: mcp_user_guide/mcp-user-guide
:link-type: doc

Guides you how to use natural language prompts to construct operator definitions and ultimately produce a Kernel through MCP server and tools.

+++
[Learn more »](mcp_user_guide/mcp-user-guide)
:::

:::{grid-item-card} {octicon}`book;1.5em;sd-mr-1` KernelGen Skills User Guide
:link: skills_user_guide/skills-user-guide
:link-type: doc

Guides you how to use natural language prompts to construct operator definitions and ultimately produce a Kernel through skills.

+++
[Learn more »](skills_user_guide/skills-user-guide)
:::

:::{grid-item-card} {octicon}`broadcast;1.5em;sd-mr-1` KernelGen Web Platform Use Cases
:link: web_use_case/web-use-case-pr
:link-type: doc

Guides you how to contribute the KernelGen generated Kernel, Correctness Test, and Speedup Ratio Test to FlagGems GitHub.

+++
[Learn more »](web_use_case/web-use-case-pr)
:::

:::{grid-item-card} {octicon}`broadcast;1.5em;sd-mr-1` KernelGen Skills Use Cases
:link: skills_use_case/skills-use-case
:link-type: doc

Guides you how to generate, optimize, and specialize Kernels for various cases.

+++
[Learn more »](skills_use_case/skills-use-case)

:::

:::{grid-item-card} {octicon}`broadcast;1.5em;sd-mr-1` FAQs
:link: faqs/faqs
:link-type: doc

Information about frequently asked questions.

+++
[Learn more »](faqs/faqs)
:::

:::{grid-item-card} {octicon}`table;1.5em;sd-mr-1` Operator Map
:link: web_user_guide/operator-map
:link-type: doc

Browse the support status of operators across all hardware platforms.

+++
[Learn more »](web_user_guide/operator-map)
:::

::::

---

```{toctree}
:caption: 📑 Release Notes
:maxdepth: 5
:hidden:

release_notes/release-notes.md
```

```{toctree}
:caption: 📚 Guides
:maxdepth: 5
:hidden:

KernelGen_overview/KernelGen-overview.md
getting_started/getting-started.md
web_user_guide/web-user-guide.md
mcp_user_guide/mcp-user-guide.md
skills_user_guide/skills-user-guide.md
```

```{toctree}
:caption: ⤵️ Use Cases
:maxdepth: 5
:hidden:

web_use_case/web-use-case-pr.md
skills_use_case/skills-use-case.md
```

```{toctree}
:caption: 🗺️ Operator Map
:maxdepth: 1
:hidden:

web_user_guide/operator-map.md
```

```{toctree}
:caption: 📖 FAQs
:maxdepth: 5
:hidden:

faqs/faqs.md
```

```{toctree}
:caption: 📖 References
:maxdepth: 5
:hidden:

references/search-repo-list.md
```
