import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  forceCenter,
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type Simulation,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from 'd3-force';
import {
  Maximize2,
  Network,
  RefreshCw,
  Search,
  Sparkles,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api } from '../api';
import type { EntityNode, GraphSnapshot, RelationEdge } from '../types';

const TYPE_COLORS: Record<string, string> = {
  Technology: '#2563EB', // blue-600
  System: '#172B4D', // navy
  Model: '#7C3AED', // violet-600
  Algorithm: '#059669', // emerald-600
  Organization: '#D97706', // amber-600
  Concept: '#475569', // slate-600
  Location: '#0D9488', // teal-600
  Event: '#EA580C', // orange-600
  Person: '#DB2777', // pink-600
  Dataset: '#4F46E5', // indigo-600
  Metric: '#65A30D', // lime-600
};

function colorForType(type: string): string {
  return TYPE_COLORS[type] || '#64748B';
}

interface SimNode extends SimulationNodeDatum {
  id: string;
  data: EntityNode;
  radius: number;
}

interface SimLink extends SimulationLinkDatum<SimNode> {
  id: string;
  data: RelationEdge;
  curveOffset: number;
}

interface Props {
  graph: GraphSnapshot | null;
  highlightedNodeIds: Set<string>;
  highlightedEdgeIds: Set<string>;
  seedNodeIds: Set<string>;
  focusedNodeId: string | null;
  onSelectNode: (id: string | null) => void;
  onAskAboutEntity?: (entityName: string) => void;
}

export const KnowledgeGraphCanvas: React.FC<Props> = ({
  graph,
  highlightedNodeIds,
  highlightedEdgeIds,
  seedNodeIds,
  focusedNodeId,
  onSelectNode,
  onAskAboutEntity,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const simRef = useRef<Simulation<SimNode, SimLink> | null>(null);
  const nodesRef = useRef<SimNode[]>([]);
  const linksRef = useRef<SimLink[]>([]);
  const transformRef = useRef({ x: 0, y: 0, k: 1 });
  const dragNodeRef = useRef<SimNode | null>(null);
  const panStartRef = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null);
  const hoverNodeRef = useRef<SimNode | null>(null);
  const rafIdRef = useRef<number>(0);
  const scheduleDrawRef = useRef<() => void>(() => {});

  const [searchTerm, setSearchTerm] = useState('');
  const [activeTypeFilter, setActiveTypeFilter] = useState<string>('ALL');
  const [activeRelationFilter, setActiveRelationFilter] = useState<string>('ALL');
  const [hoveredName, setHoveredName] = useState<string | null>(null);
  const [selectedDetails, setSelectedDetails] = useState<{
    node: Record<string, unknown>;
    linked_chunks: Array<{ chunk_id: string; doc_title: string; text: string }>;
  } | null>(null);

  const entityTypes = useMemo(() => {
    if (!graph) return [];
    const counts = graph.stats.entity_types || {};
    return Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6);
  }, [graph]);

  const relationTypes = useMemo(() => {
    if (!graph) return [];
    const counts: Record<string, number> = {};
    for (const e of graph.edges) {
      counts[e.type] = (counts[e.type] || 0) + 1;
    }
    return Object.entries(counts).sort((a, b) => b[1] - a[1]);
  }, [graph]);

  const filteredIds = useMemo(() => {
    if (!graph) return new Set<string>();
    const q = searchTerm.trim().toLowerCase();

    let relAllowedNodes: Set<string> | null = null;
    if (activeRelationFilter !== 'ALL') {
      relAllowedNodes = new Set<string>();
      for (const e of graph.edges) {
        if (e.type === activeRelationFilter) {
          relAllowedNodes.add(e.source);
          relAllowedNodes.add(e.target);
        }
      }
    }

    const set = new Set<string>();
    for (const n of graph.nodes) {
      const typeOk = activeTypeFilter === 'ALL' || n.type === activeTypeFilter;
      const relOk = relAllowedNodes === null || relAllowedNodes.has(n.id);
      const searchOk = !q || n.name.toLowerCase().includes(q) || n.type.toLowerCase().includes(q);
      if (typeOk && relOk && searchOk) set.add(n.id);
    }
    return set;
  }, [graph, searchTerm, activeTypeFilter, activeRelationFilter]);

  const selectedRelations = useMemo(() => {
    if (!graph || !focusedNodeId) return [];
    return graph.edges
      .filter((e) => e.source === focusedNodeId || e.target === focusedNodeId)
      .slice(0, 12);
  }, [graph, focusedNodeId]);

  useEffect(() => {
    if (!focusedNodeId) {
      setSelectedDetails(null);
      return;
    }
    let cancelled = false;
    api
      .getNodeDetails(focusedNodeId)
      .then((res) => {
        if (!cancelled) setSelectedDetails(res);
      })
      .catch(() => {
        if (!cancelled) setSelectedDetails(null);
      });
    return () => {
      cancelled = true;
    };
  }, [focusedNodeId]);

  useEffect(() => {
    if (!focusedNodeId) return;
    const node = nodesRef.current.find((n) => n.id === focusedNodeId);
    const canvas = canvasRef.current;
    if (node && canvas && node.x !== undefined && node.y !== undefined) {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const k = Math.max(transformRef.current.k, 1.1);
      transformRef.current = {
        k,
        x: w / 2 - node.x * k,
        y: h / 2 - node.y * k,
      };
      scheduleDrawRef.current();
    }
  }, [focusedNodeId]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container || !graph) return;

    const width = container.clientWidth || 800;
    const height = container.clientHeight || 600;
    const prevPos = new Map(nodesRef.current.map((n) => [n.id, { x: n.x, y: n.y }]));

    const simNodes: SimNode[] = graph.nodes.map((n, idx) => {
      const prev = prevPos.get(n.id);
      const angle = (idx / Math.max(1, graph.nodes.length)) * Math.PI * 2;
      const spread = Math.min(260, Math.max(120, Math.sqrt(graph.nodes.length) * 24));
      return {
        id: n.id,
        data: n,
        radius: Math.min(20, Math.max(7, 7 + Math.sqrt(n.degree + 1) * 2.5)),
        x: prev?.x ?? width / 2 + Math.cos(angle) * spread,
        y: prev?.y ?? height / 2 + Math.sin(angle) * spread,
      };
    });

    const nodeMap = new Map(simNodes.map((n) => [n.id, n]));
    const rawLinks = graph.edges.filter((e) => nodeMap.has(e.source) && nodeMap.has(e.target));
    const pairBuckets = new Map<string, RelationEdge[]>();
    for (const e of rawLinks) {
      const key = e.source < e.target ? `${e.source}::${e.target}` : `${e.target}::${e.source}`;
      const bucket = pairBuckets.get(key) || [];
      bucket.push(e);
      pairBuckets.set(key, bucket);
    }

    const simLinks: SimLink[] = rawLinks.map((e) => {
      const key = e.source < e.target ? `${e.source}::${e.target}` : `${e.target}::${e.source}`;
      const bucket = pairBuckets.get(key) || [e];
      const idx = bucket.indexOf(e);
      const mid = (bucket.length - 1) / 2;
      const sign = e.source <= e.target ? 1 : -1;
      const curveOffset = bucket.length === 1 ? 0 : (idx - mid) * 24 * sign;
      return {
        id: e.id,
        source: nodeMap.get(e.source)!,
        target: nodeMap.get(e.target)!,
        data: e,
        curveOffset,
      };
    });

    nodesRef.current = simNodes;
    linksRef.current = simLinks;

    if (transformRef.current.x === 0 && transformRef.current.y === 0) {
      transformRef.current = { x: 0, y: 0, k: 1 };
    }

    const nodeCount = Math.max(1, simNodes.length);
    const linkDist = nodeCount > 120 ? 140 : 122;
    const charge = nodeCount > 120 ? -380 : -320;

    simRef.current?.stop();
    const sim = forceSimulation<SimNode, SimLink>(simNodes)
      .force(
        'link',
        forceLink<SimNode, SimLink>(simLinks)
          .id((d) => d.id)
          .distance(linkDist)
          .strength(0.48),
      )
      .force('charge', forceManyBody<SimNode>().strength(charge))
      .force('center', forceCenter(width / 2, height / 2))
      .force('x', forceX<SimNode>(width / 2).strength(0.04))
      .force('y', forceY<SimNode>(height / 2).strength(0.04))
      .force('collide', forceCollide<SimNode>().radius((d) => d.radius + 22).iterations(2));

    sim.on('tick', () => scheduleDrawRef.current());
    sim.on('end', () => scheduleDrawRef.current());

    simRef.current = sim;
    scheduleDrawRef.current();
    return () => {
      sim.stop();
    };
  }, [graph]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const intersectsRect = (
      a: [number, number, number, number],
      occupied: Array<[number, number, number, number]>,
    ) => {
      for (const b of occupied) {
        if (a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]) return true;
      }
      return false;
    };

    const renderFrame = () => {
      rafIdRef.current = 0;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      const targetW = Math.floor(w * dpr);
      const targetH = Math.floor(h * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#F8FAFC';
      ctx.fillRect(0, 0, w, h);

      const { x: tx, y: ty, k } = transformRef.current;
      ctx.translate(tx, ty);
      ctx.scale(k, k);

      const hasSubgraphHighlight = highlightedNodeIds.size > 0;
      const visibleLinks = linksRef.current.filter((link) => {
        const s = link.source as SimNode;
        const t = link.target as SimNode;
        if (s.x === undefined || s.y === undefined || t.x === undefined || t.y === undefined) return false;
        if (!filteredIds.has(s.id) || !filteredIds.has(t.id)) return false;
        if (activeRelationFilter !== 'ALL' && link.data.type !== activeRelationFilter) return false;
        return true;
      });
      const denseMode = visibleLinks.length > 55;
      const occupiedScreenRects: Array<[number, number, number, number]> = [];

      for (const link of visibleLinks) {
        const s = link.source as SimNode;
        const t = link.target as SimNode;
        if (s.x === undefined || s.y === undefined || t.x === undefined || t.y === undefined) continue;

        const isHighlightedEdge =
          highlightedEdgeIds.has(link.id) ||
          (highlightedNodeIds.has(s.id) && highlightedNodeIds.has(t.id));
        const isConnectedToFocus = focusedNodeId && (s.id === focusedNodeId || t.id === focusedNodeId);

        let alpha = denseMode ? 0.48 : 0.68;
        if (hasSubgraphHighlight) alpha = isHighlightedEdge ? 0.95 : 0.14;
        else if (focusedNodeId) alpha = isConnectedToFocus ? 0.95 : 0.2;

        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dist = Math.hypot(dx, dy) || 1;
        const ux = dx / dist;
        const uy = dy / dist;
        const nx = -uy;
        const ny = ux;
        const mx = (s.x + t.x) / 2 + nx * link.curveOffset;
        const my = (s.y + t.y) / 2 + ny * link.curveOffset;

        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        if (link.curveOffset !== 0) {
          ctx.quadraticCurveTo(mx, my, t.x, t.y);
        } else {
          ctx.lineTo(t.x, t.y);
        }
        ctx.strokeStyle = isHighlightedEdge
          ? `rgba(37, 99, 235, ${alpha})`
          : isConnectedToFocus
            ? `rgba(23, 43, 77, ${alpha})`
            : `rgba(148, 163, 184, ${alpha})`;
        ctx.lineWidth = isHighlightedEdge || isConnectedToFocus ? 2 / Math.sqrt(k) : 1.1 / Math.sqrt(k);
        ctx.stroke();

        // Arrowhead aligned with curve tangent at target
        const txVec = link.curveOffset !== 0 ? t.x - mx : dx;
        const tyVec = link.curveOffset !== 0 ? t.y - my : dy;
        const tLen = Math.hypot(txVec, tyVec) || 1;
        const tux = txVec / tLen;
        const tuy = tyVec / tLen;
        const tipX = t.x - tux * (t.radius + 4);
        const tipY = t.y - tuy * (t.radius + 4);
        const arrowLen = 6;
        ctx.beginPath();
        ctx.moveTo(tipX, tipY);
        ctx.lineTo(tipX - tux * arrowLen - tuy * 3, tipY - tuy * arrowLen + tux * 3);
        ctx.lineTo(tipX - tux * arrowLen + tuy * 3, tipY - tuy * arrowLen - tux * 3);
        ctx.closePath();
        ctx.fillStyle = isHighlightedEdge
          ? `rgba(37, 99, 235, ${alpha})`
          : isConnectedToFocus
            ? `rgba(23, 43, 77, ${alpha})`
            : `rgba(148, 163, 184, ${alpha})`;
        ctx.fill();

        const showEdgeLabel =
          isHighlightedEdge ||
          Boolean(isConnectedToFocus) ||
          (!hasSubgraphHighlight && !denseMode && k > 1.25 && link.curveOffset === 0);

        if (showEdgeLabel) {
          const lx = link.curveOffset !== 0 ? (s.x + 2 * mx + t.x) / 4 : (s.x + t.x) / 2;
          const ly = link.curveOffset !== 0 ? (s.y + 2 * my + t.y) / 4 : (s.y + t.y) / 2;
          const sxPos = lx * k + tx;
          const syPos = (ly - 3) * k + ty;
          const estW = Math.min(130, link.data.type.length * 6 + 10);
          const rect: [number, number, number, number] = [sxPos - estW / 2, syPos - 10, sxPos + estW / 2, syPos + 3];
          if (!intersectsRect(rect, occupiedScreenRects)) {
            occupiedScreenRects.push(rect);
            ctx.font = `500 ${Math.max(8, 9 / Math.sqrt(k))}px "JetBrains Mono", monospace`;
            ctx.textAlign = 'center';
            ctx.strokeStyle = 'rgba(248, 250, 252, 0.94)';
            ctx.lineWidth = 3;
            ctx.strokeText(link.data.type, lx, ly - 3);
            ctx.fillStyle = isHighlightedEdge ? '#1D4ED8' : '#475569';
            ctx.fillText(link.data.type, lx, ly - 3);
          }
        }
      }

      const visibleNodes = nodesRef.current.filter(
        (n) => n.x !== undefined && n.y !== undefined && filteredIds.has(n.id),
      );
      // Draw lower-priority nodes first so focused/seed/highlighted nodes sit on top
      const drawOrder = [...visibleNodes].sort((a, b) => {
        const score = (n: SimNode) =>
          (focusedNodeId === n.id ? 8 : 0) +
          (hoverNodeRef.current?.id === n.id ? 4 : 0) +
          (seedNodeIds.has(n.id) ? 2 : 0) +
          (highlightedNodeIds.has(n.id) ? 1 : 0);
        return score(a) - score(b);
      });

      for (const node of drawOrder) {
        if (node.x === undefined || node.y === undefined) continue;

        const baseColor = colorForType(node.data.type);
        const isHighlighted = highlightedNodeIds.has(node.id);
        const isSeed = seedNodeIds.has(node.id);
        const isFocused = focusedNodeId === node.id;
        const isHovered = hoverNodeRef.current?.id === node.id;

        let opacity = 1;
        if (hasSubgraphHighlight && !isHighlighted) opacity = 0.2;
        else if (!hasSubgraphHighlight && focusedNodeId && !isFocused) opacity = 0.65;

        ctx.globalAlpha = opacity;

        if (isSeed || isFocused || isHighlighted) {
          ctx.beginPath();
          ctx.arc(node.x, node.y, node.radius + 4, 0, Math.PI * 2);
          ctx.fillStyle = isFocused
            ? 'rgba(217, 119, 6, 0.16)'
            : isSeed
              ? 'rgba(5, 150, 105, 0.18)'
              : 'rgba(37, 99, 235, 0.14)';
          ctx.fill();
        }

        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2);
        ctx.fillStyle = '#FFFFFF';
        ctx.fill();
        ctx.lineWidth = isFocused || isHovered ? 3 : 2;
        ctx.strokeStyle = isFocused ? '#D97706' : baseColor;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius * 0.52, 0, Math.PI * 2);
        ctx.fillStyle = baseColor;
        ctx.fill();
        ctx.globalAlpha = 1;
      }

      // Label placement pass ordered by visual priority with screen-space collision avoidance
      const labelOrder = [...visibleNodes].sort((a, b) => {
        const prio = (n: SimNode) =>
          (focusedNodeId === n.id ? 1000 : 0) +
          (hoverNodeRef.current?.id === n.id ? 500 : 0) +
          (seedNodeIds.has(n.id) ? 200 : 0) +
          (highlightedNodeIds.has(n.id) ? 100 : 0) +
          n.data.degree;
        return prio(b) - prio(a);
      });

      for (const node of labelOrder) {
        if (node.x === undefined || node.y === undefined) continue;
        const isHighlighted = highlightedNodeIds.has(node.id);
        const isFocused = focusedNodeId === node.id;
        const isHovered = hoverNodeRef.current?.id === node.id;
        const wantLabel =
          isFocused || isHovered || isHighlighted || k > 0.72 || node.data.degree >= 4;
        if (!wantLabel) continue;

        const labelText = node.data.name.length > 26 ? `${node.data.name.slice(0, 24)}…` : node.data.name;
        const sxPos = node.x * k + tx;
        const syPos = (node.y + node.radius + 14) * k + ty;
        const estW = Math.min(180, labelText.length * 6.5 + 12);
        const rect: [number, number, number, number] = [sxPos - estW / 2, syPos - 12, sxPos + estW / 2, syPos + 3];

        if (!isFocused && !isHovered && intersectsRect(rect, occupiedScreenRects)) continue;
        occupiedScreenRects.push(rect);

        ctx.globalAlpha = hasSubgraphHighlight && !isHighlighted ? 0.25 : 1;
        const fontSize = isFocused || isHovered ? 11.5 : 10.5;
        ctx.font = `600 ${fontSize}px "Inter", sans-serif`;
        ctx.textAlign = 'center';
        ctx.strokeStyle = 'rgba(248, 250, 252, 0.94)';
        ctx.lineWidth = 3;
        ctx.strokeText(labelText, node.x, node.y + node.radius + 14);
        ctx.fillStyle = '#172B4D';
        ctx.fillText(labelText, node.x, node.y + node.radius + 14);
        ctx.globalAlpha = 1;
      }

      ctx.restore();

      const simActive = Boolean(simRef.current && simRef.current.alpha() > 0.005);
      const interacting = dragNodeRef.current !== null || panStartRef.current !== null;
      if (simActive || interacting) {
        rafIdRef.current = requestAnimationFrame(renderFrame);
      }
    };

    const scheduleDraw = () => {
      if (!rafIdRef.current) {
        rafIdRef.current = requestAnimationFrame(renderFrame);
      }
    };
    scheduleDrawRef.current = scheduleDraw;

    const ro = new ResizeObserver(() => scheduleDraw());
    ro.observe(container);
    scheduleDraw();

    return () => {
      ro.disconnect();
      if (rafIdRef.current) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = 0;
      }
    };
  }, [filteredIds, activeRelationFilter, highlightedNodeIds, highlightedEdgeIds, seedNodeIds, focusedNodeId]);

  const screenToGraph = (clientX: number, clientY: number) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const { x, y, k } = transformRef.current;
    return { gx: (sx - x) / k, gy: (sy - y) / k, sx, sy };
  };

  const findNodeAt = (gx: number, gy: number): SimNode | null => {
    for (let i = nodesRef.current.length - 1; i >= 0; i--) {
      const n = nodesRef.current[i];
      if (!filteredIds.has(n.id) || n.x === undefined || n.y === undefined) continue;
      if (Math.hypot(gx - n.x, gy - n.y) <= n.radius + 5) return n;
    }
    return null;
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { gx, gy, sx, sy } = screenToGraph(e.clientX, e.clientY);
    const hit = findNodeAt(gx, gy);
    if (hit) {
      dragNodeRef.current = hit;
      hit.fx = hit.x;
      hit.fy = hit.y;
      simRef.current?.alphaTarget(0.25).restart();
      onSelectNode(hit.id);
      scheduleDrawRef.current();
    } else {
      panStartRef.current = {
        x: sx,
        y: sy,
        tx: transformRef.current.x,
        ty: transformRef.current.y,
      };
      scheduleDrawRef.current();
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { gx, gy, sx, sy } = screenToGraph(e.clientX, e.clientY);
    if (dragNodeRef.current) {
      dragNodeRef.current.fx = gx;
      dragNodeRef.current.fy = gy;
      scheduleDrawRef.current();
      return;
    }
    if (panStartRef.current) {
      transformRef.current = {
        ...transformRef.current,
        x: panStartRef.current.tx + (sx - panStartRef.current.x),
        y: panStartRef.current.ty + (sy - panStartRef.current.y),
      };
      scheduleDrawRef.current();
      return;
    }
    const prevHoverId = hoverNodeRef.current?.id;
    const hit = findNodeAt(gx, gy);
    hoverNodeRef.current = hit;
    setHoveredName(hit ? `${hit.data.name} (${hit.data.type})` : null);
    if (hit?.id !== prevHoverId) {
      scheduleDrawRef.current();
    }
  };

  const handleMouseUp = () => {
    if (dragNodeRef.current) {
      dragNodeRef.current.fx = null;
      dragNodeRef.current.fy = null;
      dragNodeRef.current = null;
      simRef.current?.alphaTarget(0);
    }
    panStartRef.current = null;
    scheduleDrawRef.current();
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const { sx, sy } = screenToGraph(e.clientX, e.clientY);
    const factor = e.deltaY < 0 ? 1.1 : 0.9;
    const prevK = transformRef.current.k;
    const nextK = Math.min(3.5, Math.max(0.28, prevK * factor));
    const ratio = nextK / prevK;
    transformRef.current = {
      k: nextK,
      x: sx - (sx - transformRef.current.x) * ratio,
      y: sy - (sy - transformRef.current.y) * ratio,
    };
    scheduleDrawRef.current();
  };

  const fitView = () => {
    const canvas = canvasRef.current;
    if (!canvas || nodesRef.current.length === 0) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of nodesRef.current) {
      if (n.x !== undefined && n.y !== undefined) {
        minX = Math.min(minX, n.x);
        maxX = Math.max(maxX, n.x);
        minY = Math.min(minY, n.y);
        maxY = Math.max(maxY, n.y);
      }
    }
    if (!Number.isFinite(minX)) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const gw = Math.max(120, maxX - minX + 120);
    const gh = Math.max(120, maxY - minY + 120);
    const k = Math.min(1.6, Math.max(0.35, Math.min(w / gw, h / gh)));
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    transformRef.current = { k, x: w / 2 - cx * k, y: h / 2 - cy * k };
    scheduleDrawRef.current();
  };

  return (
    <div className="km-card relative flex h-full w-full flex-col overflow-hidden">
      {/* Compact Top Controls Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E8F0] bg-white px-3 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 rounded border border-[#E2E8F0] bg-[#F8FAFC] px-2.5 py-1">
            <Search className="h-3.5 w-3.5 text-[#64748B]" />
            <input
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Search entities..."
              className="w-36 bg-transparent text-xs text-[#172B4D] placeholder-[#94A3B8] outline-none"
            />
            {searchTerm && (
              <button
                type="button"
                onClick={() => setSearchTerm('')}
                className="text-[#64748B] hover:text-[#172B4D]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          {relationTypes.length > 0 && (
            <select
              value={activeRelationFilter}
              onChange={(e) => setActiveRelationFilter(e.target.value)}
              aria-label="Filter by relationship type"
              className="rounded border border-[#E2E8F0] bg-white px-2 py-1 text-xs text-[#172B4D] outline-none focus:border-[#2563EB]"
            >
              <option value="ALL">All Relationships ({graph?.edges.length ?? 0})</option>
              {relationTypes.map(([rtype, count]) => (
                <option key={rtype} value={rtype}>
                  {rtype} ({count})
                </option>
              ))}
            </select>
          )}
        </div>

        {/* Entity Type Filter Chips */}
        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => setActiveTypeFilter('ALL')}
            className={`rounded px-2 py-1 text-[11px] font-medium transition ${
              activeTypeFilter === 'ALL'
                ? 'bg-[#2563EB] text-white'
                : 'border border-[#E2E8F0] bg-white text-[#64748B] hover:text-[#172B4D]'
            }`}
          >
            All ({graph?.nodes.length || 0})
          </button>
          {entityTypes.map(([etype, count]) => (
            <button
              key={etype}
              type="button"
              onClick={() => setActiveTypeFilter(activeTypeFilter === etype ? 'ALL' : etype)}
              className={`flex items-center gap-1.5 rounded px-2 py-1 text-[11px] font-medium transition ${
                activeTypeFilter === etype
                  ? 'bg-[#172B4D] text-white'
                  : 'border border-[#E2E8F0] bg-white text-[#64748B] hover:text-[#172B4D]'
              }`}
            >
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: colorForType(etype) }} />
              {etype} ({count})
            </button>
          ))}
        </div>
      </div>

      {/* Canvas Container */}
      <div ref={containerRef} className="relative min-h-0 flex-1">
        {(!graph || graph.nodes.length === 0) && (
          <div className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center p-6 text-center">
            <div className="mb-2 flex h-10 w-10 items-center justify-center rounded-md border border-[#E2E8F0] bg-white">
              <Network className="h-5 w-5 text-[#64748B]" />
            </div>
            <h3 className="text-sm font-semibold text-[#172B4D]">No Knowledge Graph Data</h3>
            <p className="mt-1 max-w-xs text-xs text-[#64748B]">
              Ingest documents or load a sample dataset in Ingest Studio to populate entities and relationships.
            </p>
          </div>
        )}

        <canvas
          ref={canvasRef}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onWheel={handleWheel}
          className={`h-full w-full ${hoveredName ? 'cursor-pointer' : 'cursor-grab active:cursor-grabbing'}`}
        />

        {/* Bottom Left Zoom Controls */}
        <div className="pointer-events-none absolute bottom-3 left-3 z-10 flex items-center gap-2">
          <div className="pointer-events-auto flex items-center gap-0.5 rounded border border-[#E2E8F0] bg-white p-1 shadow-xs">
            <button
              type="button"
              onClick={() => {
                transformRef.current.k = Math.min(3.5, transformRef.current.k * 1.2);
                scheduleDrawRef.current();
              }}
              title="Zoom In"
              className="rounded p-1.5 text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#172B4D]"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                transformRef.current.k = Math.max(0.28, transformRef.current.k * 0.85);
                scheduleDrawRef.current();
              }}
              title="Zoom Out"
              className="rounded p-1.5 text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#172B4D]"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={fitView}
              title="Fit Graph"
              className="rounded p-1.5 text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#172B4D]"
            >
              <Maximize2 className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => simRef.current?.alpha(0.6).restart()}
              title="Re-run Layout"
              className="rounded p-1.5 text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#172B4D]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>

          {hoveredName && (
            <div className="rounded border border-[#E2E8F0] bg-white px-2.5 py-1 text-[11px] font-medium text-[#172B4D] shadow-xs">
              {hoveredName}
            </div>
          )}
        </div>

        {/* Subgraph Legend when active */}
        {highlightedNodeIds.size > 0 && (
          <div className="pointer-events-none absolute bottom-3 right-3 z-10 flex items-center gap-3 rounded border border-[#E2E8F0] bg-white px-3 py-1.5 text-[11px] text-[#172B4D] shadow-xs">
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#059669]" /> Seed Entity
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#2563EB]" /> Subgraph ({highlightedNodeIds.size} nodes)
            </span>
          </div>
        )}

        {/* Selected Entity Inspector */}
        {focusedNodeId && selectedDetails && (
          <div className="absolute right-3 top-3 z-20 max-h-[85%] w-72 overflow-y-auto rounded-lg border border-[#E2E8F0] bg-white p-4 shadow-md">
            <div className="flex items-start justify-between gap-2">
              <div>
                <span
                  className="inline-block rounded px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-white"
                  style={{ backgroundColor: colorForType(String(selectedDetails.node.type || 'Concept')) }}
                >
                  {String(selectedDetails.node.type || 'Concept')}
                </span>
                <h4 className="mt-1.5 text-sm font-semibold text-[#172B4D]">
                  {String(selectedDetails.node.name || focusedNodeId)}
                </h4>
              </div>
              <button
                type="button"
                onClick={() => onSelectNode(null)}
                className="rounded p-1 text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#172B4D]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {Boolean(selectedDetails.node.description) && (
              <p className="mt-2 text-xs leading-relaxed text-[#475569]">
                {String(selectedDetails.node.description)}
              </p>
            )}

            <div className="mt-3 grid grid-cols-2 gap-2 text-[11px]">
              <div className="rounded border border-[#E2E8F0] bg-[#F8FAFC] p-2">
                <div className="text-[#64748B]">Degree</div>
                <div className="font-mono font-semibold text-[#172B4D]">
                  {String(selectedDetails.node.degree ?? 0)} edges
                </div>
              </div>
              <div className="rounded border border-[#E2E8F0] bg-[#F8FAFC] p-2">
                <div className="text-[#64748B]">Node ID</div>
                <div className="truncate font-mono text-[#172B4D]">{focusedNodeId}</div>
              </div>
            </div>

            {onAskAboutEntity && (
              <button
                type="button"
                onClick={() => onAskAboutEntity(String(selectedDetails.node.name || focusedNodeId))}
                className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-md bg-[#2563EB] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#1D4ED8]"
              >
                <Sparkles className="h-3.5 w-3.5" /> Query Copilot
              </button>
            )}

            {selectedRelations.length > 0 && (
              <div className="mt-4">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  Relationships ({selectedRelations.length})
                </div>
                <div className="mt-1.5 space-y-1">
                  {selectedRelations.map((rel) => (
                    <div
                      key={rel.id}
                      className="rounded border border-[#E2E8F0] bg-[#F8FAFC] px-2 py-1.5 text-[11px] text-[#172B4D]"
                    >
                      <span className="font-medium">{rel.source_name}</span>{' '}
                      <span className="font-mono text-[10px] text-[#2563EB]">{rel.type}</span>{' '}
                      <span className="font-medium">{rel.target_name}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {selectedDetails.linked_chunks.length > 0 && (
              <div className="mt-4">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  Linked Chunks ({selectedDetails.linked_chunks.length})
                </div>
                <div className="mt-1.5 space-y-2">
                  {selectedDetails.linked_chunks.slice(0, 3).map((ch) => (
                    <div key={ch.chunk_id} className="rounded border border-[#E2E8F0] bg-[#F8FAFC] p-2">
                      <div className="text-[10px] font-semibold text-[#172B4D]">{ch.doc_title}</div>
                      <div className="mt-1 line-clamp-3 text-[11px] text-[#475569]">{ch.text}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
