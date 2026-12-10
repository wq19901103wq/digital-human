"""Freeze completed, account-bound delivery materials for optional runtime lookup."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from src.infrastructure.config import ConfigError
from src.share import versions
from src.share.memory.wiki_library import SCHEMA, LibraryAdmission
from .wiki import wiki_delivery, wiki_objects


def require_library(path):
    """Verify selected pages against completed delivery artifacts once at entry.

    Saved batch manifests pin the delivery lineage; unrelated later completions
    do not alter this snapshot. No catalog status or approval flag is trusted.
    Memory consumes only the resulting in-process admission and frozen library.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
        batches = data['delivery_batches']
        if data['schema'] != SCHEMA or not batches or not data['pages']:
            raise ValueError('empty or unsupported library')
        for batch in batches:
            manifest = Path(batch['path']) / 'manifest.json'
            if sha256(manifest.read_bytes()).hexdigest() != batch['manifest_sha256']:
                raise ValueError('frozen delivery manifest changed')
        selected_jobs = {(reference['batch'], reference['id'])
                         for page in data['pages'] for reference in page['jobs']}
        delivery = wiki_delivery.inspect([batch['path'] for batch in batches],
                                         selected_jobs=selected_jobs)
        actual_batches = {b['path']: b['manifest_sha256'] for b in delivery['batches']}
        if actual_batches != {b['path']: b['manifest_sha256'] for b in batches}:
            raise ValueError('delivery manifests changed during admission')
        jobs = {(j['batch'], j['id']): j for j in delivery['jobs']}
        seen = set()
        for page in data['pages']:
            if page['id'] in seen or not page['jobs']:
                raise ValueError('duplicate or unbound page')
            seen.add(page['id'])
            for reference in page['jobs']:
                job = jobs[reference['batch'], reference['id']]
                if (not wiki_objects.eligible(job) or job['self_account'] != data['self_account']
                        or job['binding'] != reference['binding']):
                    raise ValueError('page is not an eligible completed delivery')
                source = job['files']['knowledge.json']
                original = Path(source['path']).read_bytes()
                if (sha256(original).hexdigest() != source['sha256']
                        or page['id'] != source['sha256']
                        or page['knowledge'] != json.loads(original)):
                    raise ValueError('library page differs from verified delivery')
            knowledge = page['knowledge']
            if (knowledge['schema'] != 'wiki_structured_v1'
                    or knowledge['subject']['self_account'] != data['self_account']
                    or knowledge['coverage']['sha256'] != data['source_sha256']):
                raise ValueError('library source or owner differs from delivery')
        if path.read_bytes() != raw:
            raise ValueError('library changed during admission')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError('Wiki 库交付来源核验失败: ' + str(exc)) from exc
    return LibraryAdmission(path, sha256(raw).hexdigest())


def freeze(catalog, self_account, *, source_sha256=None):
    """Reuse delivery verification once; never make model requests or change pointers."""
    path = Path(catalog)
    original = path.read_bytes()
    delivery = json.loads(original)
    # The catalog only selects pages. require_library below verifies their real
    # delivery artifacts once; validating the rendered catalog would duplicate
    # that scan without strengthening runtime admission.
    pages, source_hashes, excluded_sources = {}, set(), {}
    for job in delivery['jobs']:
        if job['self_account'] != self_account or not wiki_objects.eligible(job):
            continue
        source = job['files']['knowledge.json']
        raw = Path(source['path']).read_bytes()
        digest = sha256(raw).hexdigest()
        if digest != source['sha256']:
            raise ConfigError('冻结期间 Wiki 材料发生变化')
        data = json.loads(raw)
        if (data.get('schema') != 'wiki_structured_v1'
                or data['subject']['self_account'] != self_account
                or not data.get('coverage', {}).get('sha256')):
            raise ConfigError('Wiki 库必须由同一本人账号的有来源结构化材料组成')
        source_hash = data['coverage']['sha256']
        if source_sha256 is not None and source_hash != source_sha256:
            excluded_sources[source_hash] = excluded_sources.get(source_hash, 0) + 1
            continue
        source_hashes.add(source_hash)
        pages.setdefault(digest, dict(id=digest, knowledge=data, jobs=[]))['jobs'].append(
            dict(batch=job['batch'], id=job['id'], binding=job['binding']))
    if not pages or len(source_hashes) != 1:
        raise ConfigError('Wiki 库必须包含资料，且所有资料绑定同一原始消息来源；'
                          '混合来源目录需用 source_sha256 显式选择生成器绑定的来源')
    # One immutable input, so request-time checks stay constant as pages grow.
    library = dict(schema=SCHEMA, self_account=self_account,
        source_sha256=next(iter(source_hashes)), catalog_sha256=sha256(original).hexdigest(),
        delivery_batches=[dict(path=b['path'], manifest_sha256=b['manifest_sha256'])
                          for b in delivery['batches']],
        pages=[pages[key] for key in sorted(pages)])
    with tempfile.TemporaryDirectory(prefix='wiki-library-') as temporary:
        target = Path(temporary) / 'library.json'
        target.write_text(json.dumps(library, ensure_ascii=False, sort_keys=True) + '\n')
        require_library(target)
        if path.read_bytes() != original:
            raise ConfigError('冻结期间 Wiki 目录清单发生变化')
        ref = versions.create(Path(temporary))
    return dict(share_ref=ref, pages=len(pages), source_sha256=library['source_sha256'],
                excluded_source_jobs=dict(sorted(excluded_sources.items())), pointers_changed=False)
