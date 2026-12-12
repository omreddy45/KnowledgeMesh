from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
from neo4j import AsyncGraphDatabase
from rapidfuzz import fuzz

from app.config import settings
from app.models import EntityItem, GraphSnapshot, RelationItem
from app.services.query_router import normalize_text

logger = logging.getLogger(__name__)
logging.getLogger("neo4j.notifications").setLevel(logging.WARNING)


def _canonical_id(name: str) -> str:
    cleaned = normalize_text(name)
    slug = re.sub(r"[^a-z0-9]+", "_", cleaned.strip().lower()).strip("_")
    return slug or "entity"


class KnowledgeGraphStore:
    """
    Production Neo4j Knowledge Graph Store with a resilient Local NetworkX+JSON Mirror.
    - Uses Neo4j AsyncDriver + Cypher MERGE when Neo4j Bolt is reachable.
    - Always persists a synchronized local NetworkX graph mirror so the studio runs
      smoothly even before Docker/Neo4j Aura is started, and offers 1-click sync to Neo4j.
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.base_dir = (data_dir or settings.data_path) / "graph_store"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.mirror_path = self.base_dir / "graph_mirror.json"

        self.driver = None
        self.neo4j_connected = False
        self.last_neo4j_error: Optional[str] = None
        self._last_neo4j_fail_at: Optional[float] = None
        self._last_neo4j_target: Optional[Tuple[str, str]] = None

        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._load_mirror()

    def _load_mirror(self) -> None:
        if not self.mirror_path.exists():
            return
        try:
            data = json.loads(self.mirror_path.read_text(encoding="utf-8"))
            self.graph = nx.MultiDiGraph()
            for node in data.get("nodes", []):
                nid = node["id"]
                self.graph.add_node(nid, **{k: v for k, v in node.items() if k != "id"})
            for edge in data.get("edges", []):
                self.graph.add_edge(
                    edge["source"],
                    edge["target"],
                    key=edge["id"],
                    **{k: v for k, v in edge.items() if k not in ("source", "target")},
                )
            logger.info(
                "Loaded graph mirror: %d nodes, %d edges",
                self.graph.number_of_nodes(),
                self.graph.number_of_edges(),
            )
        except Exception as exc:
            logger.error("Failed loading graph mirror: %s", exc)

    def _save_mirror(self) -> None:
        nodes = []
        for nid, attrs in self.graph.nodes(data=True):
            nodes.append({"id": nid, **attrs})
        edges = []
        for u, v, key, attrs in self.graph.edges(keys=True, data=True):
            edges.append({"id": key, "source": u, "target": v, **attrs})
        self.mirror_path.write_text(json.dumps({"nodes": nodes, "edges": edges}, indent=2), encoding="utf-8")

    def _session(self):
        db = settings.neo4j_database or None
        return self.driver.session(database=db)

    async def connect_neo4j(self) -> bool:
        if self.driver is not None:
            try:
                await self.driver.close()
            except Exception:
                pass
            self.driver = None

        uris = [settings.neo4j_uri]
        if settings.neo4j_uri.startswith("neo4j+s://"):
            uris.append("neo4j+ssc://" + settings.neo4j_uri[len("neo4j+s://"):])

        last_exc: Optional[Exception] = None
        for uri in uris:
            driver = None
            try:
                driver = AsyncGraphDatabase.driver(
                    uri,
                    auth=(settings.neo4j_user, settings.neo4j_password),
                    connection_timeout=6.0,
                    max_connection_lifetime=120.0,
                    liveness_check_timeout=15.0,
                    keep_alive=True,
                )
                await driver.verify_connectivity()
                try:
                    async with driver.session(database=settings.neo4j_database or None) as session:
                        await session.run(
                            "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
                            "FOR (e:Entity) REQUIRE e.id IS UNIQUE"
                        )
                except Exception:
                    settings.neo4j_database = None
                    async with driver.session() as session:
                        await session.run(
                            "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
                            "FOR (e:Entity) REQUIRE e.id IS UNIQUE"
                        )

                settings.neo4j_uri = uri
                self.driver = driver
                self.neo4j_connected = True
                self.last_neo4j_error = None
                self._last_neo4j_fail_at = None
                self._last_neo4j_target = (settings.neo4j_uri, settings.neo4j_user)
                logger.info("Connected to Neo4j at %s", uri)
                return True
            except Exception as exc:
                last_exc = exc
                if driver is not None:
                    try:
                        await driver.close()
                    except Exception:
                        pass

        self.neo4j_connected = False
        self.last_neo4j_error = str(last_exc) if last_exc else "Unknown Neo4j connection error"
        self._last_neo4j_fail_at = time.monotonic()
        self._last_neo4j_target = (settings.neo4j_uri, settings.neo4j_user)
        logger.info("Neo4j not reachable at %s (%s); using local graph mirror", settings.neo4j_uri, self.last_neo4j_error)
        return False

    async def close(self) -> None:
        if self.driver is not None:
            await self.driver.close()
            self.driver = None

    async def ensure_neo4j(self) -> bool:
        if self.driver is not None and self.neo4j_connected:
            try:
                await self.driver.verify_connectivity()
                return True
            except Exception:
                self._last_neo4j_fail_at = None
        target = (settings.neo4j_uri, settings.neo4j_user)
        fail_at = getattr(self, "_last_neo4j_fail_at", None)
        if fail_at is not None and getattr(self, "_last_neo4j_target", None) == target:
            if (time.monotonic() - fail_at) < 15.0:
                return False
        return await self.connect_neo4j()

    def _resolve_entity_id(self, name: str) -> str:
        """Fuzzy + canonical entity resolution to prevent duplicate nodes like 'Neo4j' vs 'Neo4j DB'."""
        norm_name = normalize_text(name).strip()
        candidate = _canonical_id(norm_name)
        if candidate in self.graph:
            return candidate

        lower_name = norm_name.lower()
        best_id: Optional[str] = None
        best_score = 0.0

        for nid, attrs in self.graph.nodes(data=True):
            existing_name = normalize_text(str(attrs.get("name", ""))).strip().lower()
            aliases = [normalize_text(str(a)).strip().lower() for a in attrs.get("aliases", [])]
            if lower_name == existing_name or lower_name in aliases:
                return nid
            score = fuzz.token_sort_ratio(lower_name, existing_name)
            if score >= 90 and score > best_score:
                best_score = score
                best_id = nid

        return best_id or candidate

    async def upsert_triples(
        self,
        entities: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
        doc_id: str,
    ) -> Tuple[List[Dict[str, str]], int, int]:
        """Merge extracted entities and relations into both local mirror and Neo4j (if connected)."""
        name_to_id: Dict[str, str] = {}
        canonical_entities: List[Dict[str, str]] = []
        new_nodes = 0
        new_edges = 0

        for ent in entities:
            raw_name = str(ent.get("name", "")).strip()
            if not raw_name or len(raw_name) < 2:
                continue
            eid = self._resolve_entity_id(raw_name)
            name_to_id[raw_name.lower()] = eid
            etype = str(ent.get("type", "Concept")).strip() or "Concept"
            desc = str(ent.get("description", "")).strip()

            if eid not in self.graph:
                new_nodes += 1
                self.graph.add_node(
                    eid,
                    name=raw_name,
                    type=etype,
                    description=desc,
                    aliases=[],
                    doc_ids=[doc_id],
                )
            else:
                attrs = self.graph.nodes[eid]
                aliases = list(attrs.get("aliases", []))
                if raw_name.lower() != str(attrs.get("name", "")).lower() and raw_name not in aliases:
                    aliases.append(raw_name)
                doc_ids = list(attrs.get("doc_ids", []))
                if doc_id not in doc_ids:
                    doc_ids.append(doc_id)
                if desc and len(desc) > len(str(attrs.get("description", ""))):
                    attrs["description"] = desc
                attrs["aliases"] = aliases
                attrs["doc_ids"] = doc_ids

            node_attrs = self.graph.nodes[eid]
            canonical_entities.append(
                {
                    "id": eid,
                    "name": node_attrs.get("name", raw_name),
                    "type": node_attrs.get("type", etype),
                    "description": node_attrs.get("description", desc),
                }
            )

        edge_records: List[Dict[str, Any]] = []
        for rel in relations:
            src_raw = str(rel.get("source", "")).strip()
            tgt_raw = str(rel.get("target", "")).strip()
            rel_type = re.sub(r"[^A-Z0-9_]+", "_", str(rel.get("relation", "RELATED_TO")).strip().upper()).strip("_")
            if not rel_type:
                rel_type = "RELATED_TO"
            if not src_raw or not tgt_raw or src_raw.lower() == tgt_raw.lower():
                continue

            src_id = name_to_id.get(src_raw.lower()) or self._resolve_entity_id(src_raw)
            tgt_id = name_to_id.get(tgt_raw.lower()) or self._resolve_entity_id(tgt_raw)

            for nid, rname in ((src_id, src_raw), (tgt_id, tgt_raw)):
                if nid not in self.graph:
                    new_nodes += 1
                    self.graph.add_node(
                        nid,
                        name=rname,
                        type="Concept",
                        description="",
                        aliases=[],
                        doc_ids=[doc_id],
                    )
                    canonical_entities.append({"id": nid, "name": rname, "type": "Concept", "description": ""})

            edge_id = f"{src_id}__{rel_type}__{tgt_id}"
            desc = str(rel.get("description", "")).strip()
            if not self.graph.has_edge(src_id, tgt_id, key=edge_id):
                new_edges += 1
                self.graph.add_edge(
                    src_id,
                    tgt_id,
                    key=edge_id,
                    type=rel_type,
                    description=desc,
                    weight=1.0,
                    doc_id=doc_id,
                )
            else:
                edata = self.graph[src_id][tgt_id][edge_id]
                edata["weight"] = float(edata.get("weight", 1.0)) + 0.5
                if desc and not edata.get("description"):
                    edata["description"] = desc

            edge_records.append(
                {
                    "id": edge_id,
                    "source": src_id,
                    "target": tgt_id,
                    "type": rel_type,
                    "description": desc,
                    "doc_id": doc_id,
                }
            )

        self._save_mirror()

        if await self.ensure_neo4j():
            await self._write_neo4j(canonical_entities, edge_records, doc_id)

        return canonical_entities, new_nodes, new_edges

    async def _write_neo4j(
        self, entities: List[Dict[str, str]], edges: List[Dict[str, Any]], doc_id: str
    ) -> None:
        for attempt in range(2):
            if not self.driver:
                if not await self.connect_neo4j():
                    return
            try:
                async with self._session() as session:
                    if entities:
                        await session.run(
                            """
                            UNWIND $entities AS ent
                            MERGE (e:Entity {id: ent.id})
                            ON CREATE SET
                                e.name = ent.name,
                                e.type = ent.type,
                                e.description = ent.description,
                                e.doc_ids = [$doc_id]
                            ON MATCH SET
                                e.description = CASE WHEN size(ent.description) > size(coalesce(e.description,'')) THEN ent.description ELSE e.description END,
                                e.doc_ids = CASE WHEN NOT $doc_id IN coalesce(e.doc_ids, []) THEN coalesce(e.doc_ids, []) + $doc_id ELSE e.doc_ids END
                            """,
                            entities=entities,
                            doc_id=doc_id,
                        )
                    if edges:
                        grouped_edges: Dict[str, List[Dict[str, Any]]] = {}
                        for edge in edges:
                            rel_label = re.sub(r"[^A-Z0-9_]", "_", edge["type"]) or "RELATED_TO"
                            grouped_edges.setdefault(rel_label, []).append(
                                {
                                    "source": edge["source"],
                                    "target": edge["target"],
                                    "id": edge["id"],
                                    "description": edge["description"],
                                    "doc_id": edge.get("doc_id") or doc_id,
                                }
                            )
                        for rel_label, rows in grouped_edges.items():
                            await session.run(
                                f"""
                                UNWIND $rows AS row
                                MATCH (s:Entity {{id: row.source}})
                                MATCH (t:Entity {{id: row.target}})
                                MERGE (s)-[r:`{rel_label}` {{id: row.id}}]->(t)
                                ON CREATE SET r.description = row.description, r.weight = 1.0, r.doc_id = row.doc_id
                                ON MATCH SET r.weight = coalesce(r.weight, 1.0) + 0.5
                                """,
                                rows=rows,
                            )
                return
            except Exception as exc:
                logger.warning("Neo4j write attempt %d failed (%s)", attempt + 1, exc)
                self.neo4j_connected = False
                self.last_neo4j_error = str(exc)
                if attempt == 0:
                    await self.connect_neo4j()

    async def sync_local_to_neo4j(self) -> Dict[str, Any]:
        ok = await self.connect_neo4j()
        if not ok or not self.driver:
            return {"synced": False, "error": self.last_neo4j_error or "Neo4j unreachable"}

        entities = [
            {
                "id": nid,
                "name": attrs.get("name", nid),
                "type": attrs.get("type", "Concept"),
                "description": attrs.get("description", ""),
            }
            for nid, attrs in self.graph.nodes(data=True)
        ]
        edges = [
            {
                "id": key,
                "source": u,
                "target": v,
                "type": attrs.get("type", "RELATED_TO"),
                "description": attrs.get("description", ""),
                "doc_id": attrs.get("doc_id", "sync"),
            }
            for u, v, key, attrs in self.graph.edges(keys=True, data=True)
        ]
        await self._write_neo4j(entities, edges, "sync")
        return {"synced": True, "nodes": len(entities), "edges": len(edges)}

    def _compute_analytics(self) -> Tuple[Dict[str, float], Dict[str, int]]:
        if self.graph.number_of_nodes() == 0:
            return {}, {}
        simple = nx.DiGraph(self.graph)
        try:
            pr = nx.pagerank(simple, alpha=0.85)
        except Exception:
            pr = {n: 1.0 / max(1, simple.number_of_nodes()) for n in simple.nodes()}

        undirected = simple.to_undirected()
        communities: Dict[str, int] = {}
        try:
            comms = list(nx.algorithms.community.label_propagation_communities(undirected))
            for idx, group in enumerate(comms):
                for nid in group:
                    communities[nid] = idx
        except Exception:
            for idx, comp in enumerate(nx.connected_components(undirected)):
                for nid in comp:
                    communities[nid] = idx

        return pr, communities

    def get_snapshot(self, limit_nodes: int = 250) -> GraphSnapshot:
        pr, communities = self._compute_analytics()
        sorted_nodes = sorted(
            self.graph.nodes(data=True),
            key=lambda x: (self.graph.degree(x[0]), pr.get(x[0], 0.0)),
            reverse=True,
        )[:limit_nodes]
        kept_ids = {nid for nid, _ in sorted_nodes}

        nodes = [
            EntityItem(
                id=nid,
                name=attrs.get("name", nid),
                type=attrs.get("type", "Concept"),
                description=attrs.get("description", ""),
                aliases=attrs.get("aliases", []),
                degree=int(self.graph.degree(nid)),
                pagerank=round(float(pr.get(nid, 0.0)), 5),
                community=int(communities.get(nid, 0)),
                doc_ids=attrs.get("doc_ids", []),
            )
            for nid, attrs in sorted_nodes
        ]

        edges: List[RelationItem] = []
        for u, v, key, attrs in self.graph.edges(keys=True, data=True):
            if u in kept_ids and v in kept_ids:
                edges.append(
                    RelationItem(
                        id=key,
                        source=u,
                        target=v,
                        source_name=self.graph.nodes[u].get("name", u),
                        target_name=self.graph.nodes[v].get("name", v),
                        type=attrs.get("type", "RELATED_TO"),
                        description=attrs.get("description", ""),
                        weight=float(attrs.get("weight", 1.0)),
                        doc_id=attrs.get("doc_id", ""),
                    )
                )

        type_counts: Dict[str, int] = {}
        for n in nodes:
            type_counts[n.type] = type_counts.get(n.type, 0) + 1

        return GraphSnapshot(
            nodes=nodes,
            edges=edges,
            backend="neo4j" if self.neo4j_connected else "local_mirror",
            neo4j_connected=self.neo4j_connected,
            stats={
                "total_nodes": self.graph.number_of_nodes(),
                "total_edges": self.graph.number_of_edges(),
                "entity_types": type_counts,
                "neo4j_uri": settings.neo4j_uri,
                "neo4j_error": self.last_neo4j_error,
            },
        )

    async def expand_subgraph(
        self,
        seed_ids: List[str],
        hops: int = 2,
        max_nodes: int = 24,
        max_edges: int = 45,
        query_tokens: Optional[set[str]] = None,
        entity_scores: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Relevance-aware multi-hop GraphRAG expansion around seed entities.
        Uses Neo4j Cypher traversal when live, with NetworkX mirror parity and strict relevance pruning.
        """
        valid_seeds = []
        for sid in seed_ids:
            if sid in self.graph and sid not in valid_seeds:
                valid_seeds.append(sid)
        if not valid_seeds:
            return {"seed_ids": [], "nodes": [], "edges": [], "paths": [], "cypher_used": ""}

        seed_doc_ids: set[str] = set()
        for sid in valid_seeds:
            seed_doc_ids.update(self.graph.nodes[sid].get("doc_ids", []))

        cypher_query = (
            f"MATCH (s:Entity)-[r*1..{hops}]-(t:Entity) "
            f"WHERE s.id IN $seed_ids "
            f"RETURN DISTINCT s.id AS sid, t.id AS tid LIMIT {max_edges}"
        )

        q_toks = query_tokens or set()
        e_scores = entity_scores or {}

        def _node_relevance(nid: str) -> float:
            if nid in valid_seeds:
                return 10.0 + e_scores.get(nid, 0.0)
            attrs = self.graph.nodes[nid]
            name_lower = str(attrs.get("name", "")).lower()
            desc_lower = str(attrs.get("description", "")).lower()
            node_toks = set(re.findall(r"[a-z0-9_]+", f"{name_lower} {desc_lower}"))
            lex_hits = len(q_toks & node_toks) if q_toks else 0
            sem = e_scores.get(nid, 0.0)
            node_docs = set(attrs.get("doc_ids", []))
            same_doc = 1.0 if (not seed_doc_ids or (node_docs & seed_doc_ids)) else 0.0
            deg_bonus = min(self.graph.degree(nid), 10) * 0.03
            return sem * 4.0 + lex_hits * 1.5 + same_doc * 0.5 + deg_bonus

        visited = set(valid_seeds)
        neo4j_used = False

        if await self.ensure_neo4j() and self.driver is not None:
            try:
                async with self._session() as session:
                    res = await session.run(cypher_query, seed_ids=valid_seeds)
                    records = [r.data() async for r in res]
                for rec in records:
                    for key in ("sid", "tid"):
                        val = rec.get(key)
                        if val and val in self.graph and len(visited) < max_nodes:
                            node_docs = set(self.graph.nodes[val].get("doc_ids", []))
                            if not seed_doc_ids or (node_docs & seed_doc_ids) or val in valid_seeds:
                                visited.add(val)
                neo4j_used = True
            except Exception as exc:
                logger.warning("Neo4j expand_subgraph failed (%s), using mirror", exc)

        frontier = set(valid_seeds)
        undirected = self.graph.to_undirected()

        if not neo4j_used:
            for hop_idx in range(hops):
                next_frontier = set()
                for nid in frontier:
                    if nid not in undirected:
                        continue
                    neighbors = [
                        nb for nb in undirected.neighbors(nid)
                        if nb not in visited
                    ]
                    # Filter out cross-document unrelated hubs when query context is active
                    if q_toks or seed_doc_ids:
                        filtered_nb = []
                        for nb in neighbors:
                            nb_docs = set(self.graph.nodes[nb].get("doc_ids", []))
                            shares_doc = bool(seed_doc_ids and (nb_docs & seed_doc_ids))
                            sem_ok = e_scores.get(nb, 0.0) >= 0.55
                            nb_toks = set(re.findall(r"[a-z0-9_]+", str(self.graph.nodes[nb].get("name", "")).lower()))
                            lex_ok = bool(q_toks & nb_toks)
                            if (hop_idx == 0 and (shares_doc or sem_ok or lex_ok)) or (sem_ok or lex_ok):
                                filtered_nb.append(nb)
                        neighbors = filtered_nb

                    neighbors.sort(key=_node_relevance, reverse=True)
                    for nb in neighbors[:6]:
                        if len(visited) < max_nodes:
                            visited.add(nb)
                            next_frontier.add(nb)
                frontier = next_frontier
                if not frontier or len(visited) >= max_nodes:
                    break

        # Shortest bridge paths ONLY when intermediate nodes stay within relevant/same-doc context
        bridge_paths: List[List[str]] = []
        seen_paths: set[tuple[str, ...]] = set()
        for i in range(min(3, len(valid_seeds))):
            for j in range(i + 1, min(4, len(valid_seeds))):
                try:
                    path = nx.shortest_path(undirected, valid_seeds[i], valid_seeds[j])
                    if 2 <= len(path) <= 4:
                        if seed_doc_ids and any(
                            p not in valid_seeds and not (set(self.graph.nodes[p].get("doc_ids", [])) & seed_doc_ids)
                            for p in path
                        ):
                            continue
                        names = tuple(str(self.graph.nodes[p].get("name", p)) for p in path)
                        if names not in seen_paths:
                            seen_paths.add(names)
                            for pnode in path:
                                if len(visited) < max_nodes:
                                    visited.add(pnode)
                            bridge_paths.append(list(names))
                except Exception:
                    pass

        pr, communities = self._compute_analytics()
        sub_nodes = [
            EntityItem(
                id=nid,
                name=self.graph.nodes[nid].get("name", nid),
                type=self.graph.nodes[nid].get("type", "Concept"),
                description=self.graph.nodes[nid].get("description", ""),
                aliases=self.graph.nodes[nid].get("aliases", []),
                degree=int(self.graph.degree(nid)),
                pagerank=round(float(pr.get(nid, 0.0)), 5),
                community=int(communities.get(nid, 0)),
                doc_ids=self.graph.nodes[nid].get("doc_ids", []),
            ).model_dump()
            for nid in visited
            if nid in self.graph
        ]

        sub_edges = []
        seen_edge_ids: set[str] = set()
        for u, v, key, attrs in self.graph.edges(keys=True, data=True):
            edge_id = str(key)
            if u in visited and v in visited and edge_id not in seen_edge_ids:
                seen_edge_ids.add(edge_id)
                sub_edges.append(
                    RelationItem(
                        id=edge_id,
                        source=u,
                        target=v,
                        source_name=self.graph.nodes[u].get("name", u),
                        target_name=self.graph.nodes[v].get("name", v),
                        type=attrs.get("type", "RELATED_TO"),
                        description=attrs.get("description", ""),
                        weight=float(attrs.get("weight", 1.0)),
                        doc_id=attrs.get("doc_id", ""),
                    ).model_dump()
                )
                if len(sub_edges) >= max_edges:
                    break

        return {
            "seed_ids": valid_seeds,
            "nodes": sub_nodes,
            "edges": sub_edges,
            "paths": bridge_paths,
            "cypher_used": cypher_query,
        }

    @staticmethod
    def _parse_cypher_literal(raw: str, params: Optional[Dict[str, Any]] = None) -> Any:
        val = raw.strip()
        if val.startswith("$") and params:
            key = val[1:]
            if key in params:
                return params[key]
        if (val.startswith("'") and val.endswith("'")) or (val.startswith('"') and val.endswith('"')):
            return val[1:-1]
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low == "null":
            return None
        try:
            return int(val) if "." not in val else float(val)
        except ValueError:
            return val

    @staticmethod
    def _parse_inline_props(prop_str: Optional[str], params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not prop_str:
            return {}
        out: Dict[str, Any] = {}
        for part in re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*('(?:\\'|[^'])*'|\"(?:\\\"|[^\"])*\"|\$[a-zA-Z0-9_]+|[^,}]+)", prop_str):
            out[part[0].strip()] = KnowledgeGraphStore._parse_cypher_literal(part[1], params)
        return out

    @staticmethod
    def _resolve_cypher_expr(expr: str, scope: Dict[str, Dict[str, Any]]) -> Any:
        clean = expr.strip()
        type_m = re.match(r"^type\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)$", clean, re.IGNORECASE)
        if type_m:
            var = type_m.group(1)
            return scope.get(var, {}).get("type")
        id_m = re.match(r"^id\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)$", clean, re.IGNORECASE)
        if id_m:
            var = id_m.group(1)
            return scope.get(var, {}).get("id")
        prop_m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)$", clean)
        if prop_m:
            var, field = prop_m.group(1), prop_m.group(2)
            return scope.get(var, {}).get(field)
        if clean in scope:
            return scope[clean]
        return None

    def _eval_where_predicate(self, clause: str, scope: Dict[str, Dict[str, Any]], params: Optional[Dict[str, Any]]) -> bool:
        text = clause.strip()
        if not text:
            return True
        or_parts = re.split(r"\s+\bOR\b\s+", text, flags=re.IGNORECASE)
        for or_part in or_parts:
            and_parts = re.split(r"\s+\bAND\b\s+", or_part.strip(), flags=re.IGNORECASE)
            all_ok = True
            for cond in and_parts:
                c = cond.strip().strip("()")
                if not c:
                    continue
                m = re.match(
                    r"^(.+?)\s+(CONTAINS|STARTS\s+WITH|ENDS\s+WITH|<>|!=|<=|>=|=|<|>)\s+(.+)$",
                    c,
                    flags=re.IGNORECASE,
                )
                if not m:
                    raise ValueError(f"Unsupported WHERE condition in Local Mirror: '{c}'")
                lhs_expr, op_raw, rhs_raw = m.group(1).strip(), m.group(2).upper(), m.group(3).strip()
                op = re.sub(r"\s+", " ", op_raw)
                lhs = self._resolve_cypher_expr(lhs_expr, scope)
                rhs = self._parse_cypher_literal(rhs_raw, params)
                if lhs is None:
                    all_ok = False
                    break
                if op == "=":
                    ok = str(lhs).lower() == str(rhs).lower() if isinstance(lhs, str) and isinstance(rhs, str) else lhs == rhs
                elif op in ("<>", "!="):
                    ok = str(lhs).lower() != str(rhs).lower() if isinstance(lhs, str) and isinstance(rhs, str) else lhs != rhs
                elif op == "CONTAINS":
                    ok = str(rhs).lower() in str(lhs).lower()
                elif op == "STARTS WITH":
                    ok = str(lhs).lower().startswith(str(rhs).lower())
                elif op == "ENDS WITH":
                    ok = str(lhs).lower().endswith(str(rhs).lower())
                else:
                    try:
                        lf, rf = float(lhs), float(rhs)
                        ok = (lf > rf) if op == ">" else (lf < rf) if op == "<" else (lf >= rf) if op == ">=" else (lf <= rf)
                    except (TypeError, ValueError):
                        ok = False
                if not ok:
                    all_ok = False
                    break
            if all_ok:
                return True
        return False

    @staticmethod
    def _split_csv_outside_parens(text: str) -> List[str]:
        parts: List[str] = []
        buf: List[str] = []
        depth = 0
        for ch in text:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            if ch == "," and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        if buf:
            parts.append("".join(buf).strip())
        return [p for p in parts if p]

    async def run_cypher(self, query: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute live Neo4j Cypher if connected, or evaluate a documented read-only Cypher subset on the local mirror."""
        if await self.ensure_neo4j() and self.driver is not None:
            try:
                async with self._session() as session:
                    result = await session.run(query, **(params or {}))
                    records = [record.data() async for record in result]
                return {"backend": "neo4j", "rows": records[:100], "count": len(records)}
            except Exception as exc:
                return {"backend": "neo4j", "error": str(exc), "rows": [], "count": 0}

        raw_q = re.sub(r"\s+", " ", query.strip()).rstrip(";")
        q_upper = raw_q.upper()
        unsupported_keywords = ("CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP", "CALL", "UNWIND", "OPTIONAL MATCH")
        for kw in unsupported_keywords:
            if re.search(rf"\b{kw}\b", q_upper):
                return {
                    "backend": "local_mirror",
                    "error": f"Unsupported Cypher clause '{kw}' in Local Mirror emulator (read-only MATCH subset supported; start Neo4j for full Cypher).",
                    "rows": [],
                    "count": 0,
                }
        if re.search(r"\[\s*[a-zA-Z_0-9]*\*", raw_q):
            return {
                "backend": "local_mirror",
                "error": "Variable-length path syntax '[*...]' is not supported in Local Mirror emulator. Use single-hop MATCH or start Neo4j.",
                "rows": [],
                "count": 0,
            }

        m_clauses = re.match(
            r"^MATCH\s+(.+?)(?:\s+WHERE\s+(.+?))?(?:\s+RETURN\s+(.+?))?(?:\s+ORDER\s+BY\s+(.+?))?(?:\s+LIMIT\s+(\d+))?$",
            raw_q,
            flags=re.IGNORECASE,
        )
        if not m_clauses:
            return {
                "backend": "local_mirror",
                "error": "Unsupported query syntax for Local Mirror. Supported subset: MATCH ... [WHERE ...] RETURN ... [ORDER BY ...] [LIMIT N].",
                "rows": [],
                "count": 0,
            }

        match_part, where_part, return_part, order_part, limit_str = m_clauses.groups()
        lim = min(int(limit_str), 200) if limit_str else 25
        pr, comms = self._compute_analytics()

        def _node_record(nid: str, attrs: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "id": nid,
                "name": attrs.get("name", nid),
                "type": attrs.get("type", "Concept"),
                "description": attrs.get("description", ""),
                "degree": int(self.graph.degree(nid)),
                "pagerank": round(float(pr.get(nid, 0.0)), 5),
                "community": int(comms.get(nid, 0)),
            }

        rel_pat = re.match(
            r"^\(\s*([a-zA-Z_][a-zA-Z0-9_]*)?(?::([a-zA-Z_][a-zA-Z0-9_]*))?(?:\s*\{([^}]*)\})?\s*\)"
            r"\s*-\[\s*([a-zA-Z_][a-zA-Z0-9_]*)?(?::([a-zA-Z_][a-zA-Z0-9_]*))?(?:\s*\{([^}]*)\})?\s*\]-(>?)\s*"
            r"\(\s*([a-zA-Z_][a-zA-Z0-9_]*)?(?::([a-zA-Z_][a-zA-Z0-9_]*))?(?:\s*\{([^}]*)\})?\s*\)$",
            match_part.strip(),
        )
        node_pat = re.match(
            r"^\(\s*([a-zA-Z_][a-zA-Z0-9_]*)?(?::([a-zA-Z_][a-zA-Z0-9_]*))?(?:\s*\{([^}]*)\})?\s*\)$",
            match_part.strip(),
        )

        scopes: List[Dict[str, Dict[str, Any]]] = []
        try:
            if rel_pat:
                s_var, s_lbl, s_props_s, r_var, r_lbl, r_props_s, directed, t_var, t_lbl, t_props_s = rel_pat.groups()
                s_var = s_var or "s"
                r_var = r_var or "r"
                t_var = t_var or "t"
                s_inline = self._parse_inline_props(s_props_s, params)
                r_inline = self._parse_inline_props(r_props_s, params)
                t_inline = self._parse_inline_props(t_props_s, params)

                edges_iter = list(self.graph.edges(keys=True, data=True))
                for u, v, key, attrs in edges_iter:
                    candidates = [(u, v)] if directed == ">" else [(u, v), (v, u)]
                    for cu, cv in candidates:
                        s_rec = _node_record(cu, self.graph.nodes[cu])
                        t_rec = _node_record(cv, self.graph.nodes[cv])
                        r_rec = {
                            "id": str(key),
                            "type": attrs.get("type", "RELATED_TO"),
                            "description": attrs.get("description", ""),
                            "weight": float(attrs.get("weight", 1.0)),
                            "doc_id": attrs.get("doc_id", ""),
                        }
                        if s_lbl and s_lbl.lower() != "entity" and s_rec["type"].lower() != s_lbl.lower():
                            continue
                        if t_lbl and t_lbl.lower() != "entity" and t_rec["type"].lower() != t_lbl.lower():
                            continue
                        if r_lbl and r_rec["type"].upper() != r_lbl.upper():
                            continue
                        if any(str(s_rec.get(k, "")).lower() != str(val).lower() for k, val in s_inline.items()):
                            continue
                        if any(str(t_rec.get(k, "")).lower() != str(val).lower() for k, val in t_inline.items()):
                            continue
                        if any(str(r_rec.get(k, "")).lower() != str(val).lower() for k, val in r_inline.items()):
                            continue
                        sc = {s_var: s_rec, r_var: r_rec, t_var: t_rec}
                        if where_part and not self._eval_where_predicate(where_part, sc, params):
                            continue
                        scopes.append(sc)
            elif node_pat:
                n_var, n_lbl, n_props_s = node_pat.groups()
                n_var = n_var or "n"
                n_inline = self._parse_inline_props(n_props_s, params)
                for nid, attrs in self.graph.nodes(data=True):
                    n_rec = _node_record(nid, attrs)
                    if n_lbl and n_lbl.lower() != "entity" and n_rec["type"].lower() != n_lbl.lower():
                        continue
                    if any(str(n_rec.get(k, "")).lower() != str(val).lower() for k, val in n_inline.items()):
                        continue
                    sc = {n_var: n_rec}
                    if where_part and not self._eval_where_predicate(where_part, sc, params):
                        continue
                    scopes.append(sc)
            else:
                return {
                    "backend": "local_mirror",
                    "error": "Unsupported MATCH pattern in Local Mirror. Supported: (n:Entity) or (s)-[r]->(t).",
                    "rows": [],
                    "count": 0,
                }
        except ValueError as exc:
            return {"backend": "local_mirror", "error": str(exc), "rows": [], "count": 0}

        # Apply ORDER BY on scopes before projection so e.g. ORDER BY e.degree DESC works even if degree isn't in RETURN
        if order_part:
            ord_items = self._split_csv_outside_parens(order_part)
            for ord_expr in reversed(ord_items):
                om = re.match(r"^(.+?)(?:\s+(ASC|DESC))?$", ord_expr.strip(), flags=re.IGNORECASE)
                if om:
                    expr_str, direction = om.group(1).strip(), (om.group(2) or "ASC").upper()
                    scopes.sort(
                        key=lambda sc: (
                            self._resolve_cypher_expr(expr_str, sc) is None,
                            self._resolve_cypher_expr(expr_str, sc)
                            if isinstance(self._resolve_cypher_expr(expr_str, sc), (int, float))
                            else str(self._resolve_cypher_expr(expr_str, sc) or "").lower(),
                        ),
                        reverse=(direction == "DESC"),
                    )

        # Projection & simple count() aggregation
        rows: List[Dict[str, Any]] = []
        ret_items = self._split_csv_outside_parens(return_part) if return_part else []
        is_count_only = ret_items and all(
            re.match(r"^count\(", item.split(" AS ")[0].strip(), re.IGNORECASE)
            for item in [re.sub(r"\s+as\s+", " AS ", i, flags=re.IGNORECASE) for i in ret_items]
        )

        if is_count_only:
            agg_row: Dict[str, Any] = {}
            for item in ret_items:
                am = re.match(r"^(count\([^)]*\))(?:\s+AS\s+([a-zA-Z_][a-zA-Z0-9_]*))?$", item.strip(), flags=re.IGNORECASE)
                if am:
                    col_name = am.group(2) or am.group(1)
                    agg_row[col_name] = len(scopes)
            rows.append(agg_row)
        else:
            for sc in scopes[:lim]:
                if not ret_items or ret_items == ["*"]:
                    if rel_pat:
                        s_v = (rel_pat.group(1) or "s")
                        r_v = (rel_pat.group(4) or "r")
                        t_v = (rel_pat.group(8) or "t")
                        rows.append({
                            "source": sc[s_v]["name"],
                            "source_type": sc[s_v]["type"],
                            "relation": sc[r_v]["type"],
                            "target": sc[t_v]["name"],
                            "target_type": sc[t_v]["type"],
                            "weight": sc[r_v]["weight"],
                        })
                    else:
                        n_v = (node_pat.group(1) or "n") if node_pat else "n"
                        rows.append(sc[n_v])
                else:
                    row: Dict[str, Any] = {}
                    for item in ret_items:
                        am = re.match(r"^(.+?)(?:\s+AS\s+([a-zA-Z_][a-zA-Z0-9_]*))?$", item.strip(), flags=re.IGNORECASE)
                        if am:
                            expr_str, alias = am.group(1).strip(), am.group(2)
                            col = alias or expr_str
                            row[col] = self._resolve_cypher_expr(expr_str, sc)
                    rows.append(row)

        return {
            "backend": "local_mirror",
            "note": "Executed via Local Mirror Cypher subset (supports MATCH node/edge, WHERE, RETURN projections, ORDER BY, LIMIT; start Neo4j for full Cypher).",
            "rows": rows,
            "count": len(rows),
        }

    async def delete_document(self, doc_id: str) -> None:
        edges_to_remove = [
            (u, v, key)
            for u, v, key, attrs in self.graph.edges(keys=True, data=True)
            if attrs.get("doc_id") == doc_id
        ]
        for u, v, key in edges_to_remove:
            self.graph.remove_edge(u, v, key=key)

        nodes_to_remove = []
        for nid, attrs in list(self.graph.nodes(data=True)):
            doc_ids = [d for d in attrs.get("doc_ids", []) if d != doc_id]
            attrs["doc_ids"] = doc_ids
            if not doc_ids and self.graph.degree(nid) == 0:
                nodes_to_remove.append(nid)
        for nid in nodes_to_remove:
            self.graph.remove_node(nid)

        self._save_mirror()

        if await self.ensure_neo4j() and self.driver is not None:
            try:
                async with self._session() as session:
                    await session.run("MATCH ()-[r {doc_id: $doc_id}]-() DELETE r", doc_id=doc_id)
                    await session.run(
                        "MATCH (e:Entity) WHERE $doc_id IN e.doc_ids "
                        "SET e.doc_ids = [d IN e.doc_ids WHERE d <> $doc_id] "
                        "WITH e WHERE size(e.doc_ids) = 0 AND NOT (e)--() DELETE e",
                        doc_id=doc_id,
                    )
            except Exception as exc:
                logger.warning("Neo4j delete cleanup failed: %s", exc)

    def all_entities(self) -> List[Dict[str, str]]:
        return [
            {
                "id": nid,
                "name": str(attrs.get("name", nid)),
                "type": str(attrs.get("type", "Concept")),
                "description": str(attrs.get("description", "")),
            }
            for nid, attrs in self.graph.nodes(data=True)
        ]

    async def clear(self) -> None:
        self.graph.clear()
        self._save_mirror()
        if await self.ensure_neo4j() and self.driver is not None:
            try:
                async with self._session() as session:
                    await session.run("MATCH (n:Entity) DETACH DELETE n")
            except Exception as exc:
                logger.warning("Neo4j clear failed: %s", exc)


graph_store = KnowledgeGraphStore()
