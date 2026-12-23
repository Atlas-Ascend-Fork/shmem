# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Decode the versioned records in a single PE log. All other lines are diagnostics."""
from ..common import BenchmarkError, parse_json, require


class ValidationFailure(BenchmarkError):
    """A worker supplied structured evidence of a failed data check."""


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _timing(timing):
    require(isinstance(timing, dict) and all(isinstance(timing.get(k), str) and timing[k]
            for k in ('source', 'frequency_source', 'scope', 'sample_scope')), 'invalid native timer identity')
    require(integer(timing.get('frequency_hz'), 1) and integer(timing.get('total_cycles'), 1),
            'invalid frequency or elapsed cycles')
    directions = timing.get('directions')
    require(isinstance(directions, list) and all(isinstance(d, dict) and
            integer(d.get('direction_id')) and integer(d.get('total_cycles'), 1) for d in directions),
            'invalid native direction samples')
    for direction in directions:
        if 'core_samples' in direction:
            samples = direction['core_samples']
            require(isinstance(samples, list) and all(isinstance(s, dict) and integer(s.get('core_id'))
                    and integer(s.get('cycles'), 1) for s in samples), 'invalid native core samples')


def parse_log(text):
    records = []
    for line in text.replace('\r\n', '\n').split('\n'):
        tag, _, payload = line.partition(' ')
        if tag not in ('BENCH_RESULT', 'BENCH_FAILURE'):
            continue
        try:
            row = parse_json(payload)
        except (ValueError, RecursionError) as exc:
            raise BenchmarkError(f'invalid {tag} JSON: {exc}') from exc
        require(isinstance(row, dict) and type(row.get('version')) is int and row['version'] == 1,
                'unknown native result version')
        require(row.get('phase') in ('measurement', 'correctness') and isinstance(row.get('worker'), str)
                and integer(row.get('rank')), 'invalid native result identity')
        if tag == 'BENCH_FAILURE':
            require(isinstance(row.get('kind'), str) and row['kind'], 'missing native failure kind')
            require(isinstance(row.get('details'), dict), 'native failure details must be an object')
        else:
            require(all(isinstance(row.get(k), str) and row[k] for k in ('engine', 'operation', 'dtype')) and
                    integer(row.get('world_size'), 1) and 'size_bytes' in row and
                    (row['size_bytes'] is None or integer(row['size_bytes'])) and row.get('status') == 'pass',
                    'invalid success identity')
            require(all(isinstance(row.get(k), dict) for k in ('execution', 'validation', 'details')) and
                    {'epoch', 'counts', 'timing'} <= row.keys(), 'incomplete native result')
            check = row['validation']
            require(check.get('status') in ('pass', 'not_requested', 'not_applicable') and
                    all(k in check and (integer(check[k]) or check[k] is None)
                        for k in ('checked_bytes', 'checked_messages', 'failures')), 'invalid validation counters')
            require(check['failures'] in (0, None) and (check['status'] != 'pass' or check['failures'] == 0),
                    'success receipt contains failed or unknown checks')
            if row['phase'] == 'correctness':
                require(integer(row['epoch']) and row['timing'] is None, 'invalid correctness epoch or timing')
            else:
                require(row['epoch'] is None, 'measurement must have null epoch')
            if row['timing'] is not None:
                _timing(row['timing'])
            counts = row['counts']
            if counts is not None:
                require(isinstance(counts, dict), 'invalid native counts')
                values = [v for k, v in counts.items() if k not in ('scope', 'source', 'interval')]
                require(all(v is None or integer(v) for v in values), 'invalid native count')
                if any(v is not None for v in values) or 'scope' in counts or 'source' in counts:
                    require(counts.get('scope') in ('issuer', 'per_pe', 'team') and
                            isinstance(counts.get('source'), str) and counts['source'] and
                            counts.get('interval') == row['phase'], 'invalid count scope, interval or source')
        records.append((tag, row))
    return records


def expect_fields(row, **fields):
    require(isinstance(row, dict), 'missing native evidence object')
    for key, expected in fields.items():
        value = row.get(key)
        require(key in row and type(value) is type(expected) and value == expected,
                f'result: native {key} differs from request/evidence')


def expect_counts(counts, **expected):
    expect_fields(counts, **expected)
    require(all(v is None for k, v in counts.items() if k not in expected),
            'result: native worker does not account for the additional counter')
