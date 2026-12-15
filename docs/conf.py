# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
import subprocess
import warnings
import os
from pathlib import Path
from urllib.parse import quote, urlsplit
from docutils import nodes
from sphinx import addnodes
from sphinx.locale import admonitionlabels

admonitionlabels['remark'] = ('', '')

GIT_COMMAND = """\
git symbolic-ref -q --short HEAD \
|| git describe --tags --exact-match 2> /dev/null \
|| git rev-parse HEAD"""
try:
    branch = subprocess.check_output(["/bin/bash", "-c", GIT_COMMAND]).strip().decode()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"]).strip().decode()
except subprocess.CalledProcessError:
    branch = "main"
    revision = "master"
    warnings.warn("无法获取 Git 版本，使用 main/xml 读取 Doxygen 数据，仓库链接指向 master。")

PROJECT = "SHMEM Guidebook"
AUTHOR = "Ascend"
COPYRIGHT_INFO = " 2025 Huawei Technologies Co., Ltd."
RELEASE = "1.0.0"
HTML_SHOW_SPHINX = False

project = PROJECT
author = AUTHOR
copyright = COPYRIGHT_INFO
release = RELEASE
version = RELEASE.split('.')[0]

extensions = [
    'myst_parser',
    'breathe',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.viewcode',
]

myst_heading_anchors = 4
myst_linkify_fuzzy_links = False
myst_enable_extensions = [
    "linkify",
]

templates_path = ["_templates"]
exclude_patterns = ["README.md", "README_en.md", "**/README.md"]

source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

html_theme = 'sphinx_rtd_theme'
html_theme_options = {
    'sticky_navigation': True,
    'includehidden': False,
    'logo_only': False,
}

toc_depth = 4
toc_object_entries_show_parents = 'hide'

html_static_path = ["_static"]
html_css_files = [
    'css/custom.css',
]

breathe_projects = {"ACLSHMEM_CPP_API": f"./{branch}/xml"}
breathe_default_project = "ACLSHMEM_CPP_API"

if not os.path.exists('_static/css'):
    os.makedirs('_static/css', exist_ok=True)

css_content = """
.rst-content .admonition.remark .admonition-title {
    display: none !important;
}

.rst-content .admonition.remark {
    font-weight: bold !important;
}

.rst-content .admonition.remark code,
.rst-content .admonition.remark pre {
    font-weight: normal !important;
}

.rst-content .admonition.remark {
    background: #f0f9ff !important;
    border-left: 5px solid #3b82f6 !important;
    border-radius: 8px;
    margin: 20px 0;
    padding: 20px !important;
    box-shadow: 0 2px 8px rgba(59, 130, 246, 0.1);
}
"""

css_path = '_static/css/custom.css'
with open(css_path, 'w', encoding='utf-8') as f:
    f.write(css_content)


def resolve_manual_links(app, doctree):
    # MyST may escape query separators before the HTML writer escapes them again.
    for link in doctree.findall(nodes.reference):
        if "?" in link.get("refuri", ""):
            link["refuri"] = link["refuri"].replace("&amp;", "&")

    for node in doctree.findall(addnodes.pending_xref):
        if node.get("reftype") != "myst" or not node["reftarget"].startswith("../"):
            continue
        # MyST stores known documents relative to docs/ and other paths relative to the page.
        if node.get("refdomain") == "doc":
            path = node["reftarget"] + ".md"
            fragment = node.get("reftargetid")
        else:
            target = urlsplit(node["reftarget"])
            path, _ = app.env.relfn2path(target.path, node["refdoc"])
            fragment = target.fragment
        if path.startswith("../") and not path.startswith("../../"):
            url = f"https://gitcode.com/cann/shmem/blob/{revision}/{quote(path[3:])}"
            if fragment:
                url += "#" + fragment
            node.replace_self(nodes.reference("", "", *node.children, refuri=url))


def manual_redirects():
    # The published manual predates the zh/ and en/ subdirectories in master.
    for old, new in {
        "quickstart": "quick_start",
        "compilation_build_guide": "installation/build",
        "code_organization": "developer_guide/code_organization",
        "coding_style_guide": "developer_guide/coding_style",
        "public-headers-and-libraries": "api/headers_and_libraries",
        "glossary": "user_guide/glossary",
    }.items():
        yield old, "zh/" + new
        yield old + "_en", "en/" + new
    yield "SECURITY_en", "en/user_guide/security"
    for old, new in {"def": "types", "host_api": "host_api", "device_api": "device_api"}.items():
        yield "api/" + old, "sphinx/" + new
        yield "zh/api/" + old, "sphinx/" + new
    published_pages = {
        "api/pythonAPI": "api/python",
        "api/env_vars_intro": "user_guide/environment_variables",
        "debug/Troubleshooting_FAQs": "troubleshooting/common_issues",
        "debug/dump_debug": "troubleshooting/kernel_debugging",
        "debug/log_debug": "troubleshooting/logging",
        "debug/tools_debug": "troubleshooting/debugging_tools",
        "debug/profiling": "developer_guide/cycle_profiling",
        "example/api_demo": "examples/api_examples",
        "example/example": "examples/init_and_allgather",
        "principles/config_store_bootstrap": "developer_guide/architecture/config_store_bootstrap",
        "principles/init_finalize": "developer_guide/architecture/init_finalize",
        "principles/multi_instance": "user_guide/multi_instance",
        "principles/team": "user_guide/teams",
        "tools/shmem_config_guide": "user_guide/tools/shmem_config",
    }
    for old, new in published_pages.items():
        yield old, "zh/" + new
    for old, new in {
        **published_pages,
        "api/atomic_api_sync_async_comparison": "user_guide/atomic_operations",
        "api/stream_api_usage": "user_guide/stream_operations",
        "api/sync_barrier_api_usage": "user_guide/synchronization",
        "deployment/shmem_so_library_dependencies": "installation/library_deployment",
        "tools/pre-commit_guide": "developer_guide/pre_commit",
        "tools/root_info_generate_user_guide": "user_guide/tools/root_info_generate",
    }.items():
        for lang in ("zh/", "en/"):
            yield lang + old, lang + new


def write_manual_redirects(app, exception):
    if exception or app.builder.name != "html":
        return
    # Sphinx assigns sequential IDs to some headings. Preserve the old section, even if its ID changed.
    anchors = {
        "quickstart": {"shmem": "unique-id"},
        "principles/config_store_bootstrap": {"id14": "id15", "id15": "id16"},
        "principles/multi_instance": {"id14": "mte", "id15": "id14", "id16": "id15"},
        "coding_style_guide": {
            "shmem-coding-style-guide": "shmem",
            "host-api-device-api": "host-apidevice-api",
            "device-release-debug": "devicerelease-debug",
            "cache-linel2-cache-line-page": "cache-linel2-cache-linepage",
            **{f"id{i}": f"id{i + 1}" for i in range(18, 50)},
        },
        "coding_style_guide_en": {"completion-interfaces": "waiting-for-communication-to-complete"},
    }
    for old, new in manual_redirects():
        if old in app.env.found_docs:
            continue
        page = Path(app.outdir) / (old + ".html")
        page.parent.mkdir(parents=True, exist_ok=True)
        target = app.builder.get_relative_uri(old, new)
        page.write_text(f"""<!doctype html><meta charset="utf-8"><title>SHMEM</title>
<link rel="canonical" href="{target}">
<a href="{target}">SHMEM documentation</a>
<script>
const anchors = {json.dumps(anchors.get(old, {}))};
const id = location.hash.slice(1);
const hash = typeof anchors[id] === "string" ? "#" + anchors[id] : location.hash;
location.replace("{target}" + location.search + hash);
</script>
""", encoding="utf-8")


def keep_navigation_in_language(app, pagename, templatename, context, doctree):
    # Sphinx includes hidden toctrees in Previous/Next links, even when the sidebar omits them.
    for direction, target in zip(("prev", "next"), app.builder.relations.get(pagename, [])[1:]):
        if target and pagename.startswith("en/") != target.startswith("en/"):
            context[direction] = None


def setup(app):
    app.connect("html-page-context", keep_navigation_in_language)
    app.connect("doctree-read", resolve_manual_links)
    app.connect("build-finished", write_manual_redirects)
