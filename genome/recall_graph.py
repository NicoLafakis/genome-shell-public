"""One explicit projected hop over already admitted claims; no retained index."""
from dataclasses import dataclass
from .contracts import RelatedPath, Unavailable
from .recall_policy import score

POLICY = 'explicit-relations-v1'
FORMAT = 'related-v1'


@dataclass(frozen=True)
class RelatedRanking:
    retained_seed_ids: tuple
    retained_edges: tuple
    ordered_candidate_ids: tuple
    selected_entries: tuple
    selected_paths: tuple
    incomplete: bool


def _endpoint(raw):
    if type(raw) is not str:
        raise Unavailable('Malformed admitted source relationship')
    sid, separator, revision = raw.rpartition(':')
    if (not separator or len(sid) != 32 or not revision or
            any(c not in '0123456789' for c in revision)):
        raise Unavailable('Malformed admitted source relationship')
    try:
        number = int(revision)
    except ValueError:
        raise Unavailable('Malformed admitted source relationship') from None
    if number < 1 or str(number) != revision:
        raise Unavailable('Malformed admitted source relationship')
    return sid, number


def rank_related(*, eligible, links, runs, owner, scope, limit):
    """Inputs are current eligible claim/support/value tuples and support-root links.

    The intermediate fields are internal observations for deterministic tests only.
    Relationship directions never authorize, resolve truth or add independence.
    """
    claims = {claim: (supports, value) for claim, supports, value in eligible}
    roots = {}
    for claim, supports, _ in eligible:
        for sid, revision, *_ in supports:
            roots.setdefault((sid, revision), set()).add(claim)
    projected = set()
    for sid, revision, supersedes, contradiction in links:
        source = sid, revision
        if source not in roots:
            continue
        for kind, raw in (('supersedes', supersedes), ('contradiction', contradiction)):
            if raw is None:
                continue
            target = _endpoint(raw)
            if target in roots and any(a != b for a in roots[source] for b in roots[target]):
                projected.add((sid, revision, kind, *target))
    ordered_edges = tuple(sorted(projected))
    edges = ordered_edges[:64]
    unique = frozenset(runs)
    direct = []
    for claim, (supports, value) in claims.items():
        value_score, _ = score(runs, value, _unique_query=unique)
        if value_score:
            direct.append((claim, supports, value_score))
    direct.sort(key=lambda row: (-row[2], row[0]))
    positive_ids = {row[0] for row in direct}
    seeds = direct[:32]
    neighbors = {}
    for seed, seed_supports, seed_score in seeds:
        for sid, revision, kind, target, target_revision in edges:
            source_claims = roots[(sid, revision)]
            target_claims = roots[(target, target_revision)]
            discovered = set()
            if seed in source_claims: discovered.update(target_claims)
            if seed in target_claims: discovered.update(source_claims)
            for neighbor in discovered - positive_ids:
                path = RelatedPath(seed_claim=('claim', owner, scope, seed), seed_score=seed_score,
                    seed_supports=seed_supports, edge_type=kind,
                    source_endpoint=('source', owner, scope, sid, revision),
                    target_endpoint=('source', owner, scope, target, target_revision),
                    neighbor_claim=('claim', owner, scope, neighbor))
                tie = (-seed_score, seed, kind, sid, target)
                if neighbor not in neighbors or tie < neighbors[neighbor][0]:
                    neighbors[neighbor] = tie, path
    adjacent = sorted(neighbors, key=lambda claim: (neighbors[claim][0][0], claim))
    entries = list(seeds)
    paths = [None] * len(seeds)
    for claim in adjacent:
        path = neighbors[claim][1]
        entries.append((claim, claims[claim][0], path.seed_score))
        paths.append(path)
    incomplete = len(direct) > 32 or len(ordered_edges) > 64 or len(entries) > 32
    return RelatedRanking(tuple(row[0] for row in seeds), edges, tuple(row[0] for row in entries),
                          tuple(entries[:32][:limit]), tuple(paths[:32][:limit]), incomplete)
