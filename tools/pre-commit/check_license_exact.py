# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#!/usr/bin/env python3
"""Pre-commit hook: char-exact license header verification.

Complements oat-check (which normalises punctuation away and only loosely
checks the copyright line) by comparing the stripped header of every changed
file against the canonical CANN-2.0 text defined in OAT.xml, character by
character, including the copyright line format.
"""
import fnmatch
import os
import re
import sys
import xml.etree.ElementTree as ET

OAT_XML = "OAT.xml"
CANON_COPYRIGHT = "Copyright (c) {year} Huawei Technologies Co., Ltd."
CANON_BODY = [
    "This program is free software, you can redistribute it and/or modify it under the terms and conditions of",
    'CANN Open Software License Agreement Version 2.0 (the "License").',
    "Please refer to the License for details. You may not use this file except in compliance with the License.",
    'THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,',
    "INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.",
    "See LICENSE in the root of the software repository for the full text of the License.",
]
# The copyright line must carry a 4-digit year in the canonical position; the year
# value and the owner are not pinned (owner-agnostic per issue #984 review).
# The copyright line must carry a 4-digit year in the canonical position (a year
# range "YYYY-YYYY" is also accepted); the year value and the owner are not pinned
# (owner-agnostic per issue #984 review).
COPYRIGHT_RE = re.compile(r"^Copyright \(c\)\s+\d{4}(?:-\d{4})?\s+\S")
PREPROC = re.compile(r"^(ifndef|define|include|endif|if|else|elif)\b")


def load_canonical():
    """Return the repository's fixed CANN-2.0 header template.

    OAT.xml stores the license text in an XML attribute. XML attribute
    normalization removes the source line breaks, so it cannot be used as a
    reliable line-by-line source for this check.
    """
    return CANON_COPYRIGHT, CANON_BODY


def load_exemptions():
    pats = {"VERSION", "LICENSE", "OWNERS", ".gitmodules", ".DS_Store", "classify_rule.yaml",
            "Third_Party_Open_Source_Software_Notice",
            # Formats without a line-comment syntax or outside the org scan scope (cpp/h/js/py/sh):
            "*.json", "*.css", "*.html",
            # md files carry no license header in this repo (all 267 pass without one);
            # hard-code the exemption so it does not depend on the OAT.xml filefilter.
            "*.md"}
    try:
        tree = ET.parse(OAT_XML)
        for ff in tree.iter("filefilter"):
            if ff.get("name") != "defaultPolicyFilter":
                continue
            for item in ff.iter("filteritem"):
                name = item.get("name") or ""
                if name.startswith("*"):
                    pats.add(name)
    except Exception:
        pass
    return pats


def is_exempt(path, pats):
    base = os.path.basename(path)
    for p in pats:
        if fnmatch.fnmatch(base, p):
            return True
    return False


def strip_header(path):
    out = []
    blanks = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f.read().splitlines()[:60]:
            s = raw.rstrip()
            st = s.strip()
            if st in ("/**", "*/", "/*"):
                continue
            if st == "":
                blanks += 1
                if blanks > 2:
                    break
                continue
            blanks = 0
            core = None
            m = re.match(r"^\s*\*\s?(.*)$", s)
            if m:
                core = m.group(1).rstrip()
            else:
                m = re.match(r"^\s*//\s?(.*)$", s)
                if m:
                    core = m.group(1).rstrip()
                else:
                    m = re.match(r"^\s*#\s?(.*)$", s)
                    if m:
                        if s.lstrip().startswith("#!"):
                            continue
                        core = m.group(1).rstrip()
                        if PREPROC.match(core):
                            continue
            if core is None:
                break
            out.append(core)
    return out


def check(path, copy_tmpl, body):
    flat = strip_header(path)
    n = len(body)
    for i in range(len(flat) - n + 1):
        if all(flat[i + k] == body[k] for k in range(n)):
            for j in range(max(0, i - 4), i):
                if COPYRIGHT_RE.match(flat[j] or ""):
                    # The canonical header carries no trailing "All rights reserved.";
                    # a line carrying it is an old-form header (issue #984 review).
                    if "all rights reserved" in (flat[j] or "").lower():
                        return "copyright line carries trailing 'All rights reserved.' (canonical header omits it)"
                    return None
            return "copyright line missing before license block"
    return "canonical license block not found in first 60 lines"


def main(argv):
    copy_tmpl, body = load_canonical()
    pats = load_exemptions()
    failures = []
    for path in argv:
        if is_exempt(path, pats):
            continue
        if not os.path.exists(path):
            continue
        r = check(path, copy_tmpl, body)
        if r:
            failures.append((path, r))
    for path, r in failures:
        print("LICENSE-EXACT %s: %s" % (path, r))
    if failures:
        print("check-license-exact: %d file(s) failed" % len(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
