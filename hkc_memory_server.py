#!/usr/bin/env python3
"""
HKC Memory Server (v3 - LangChain Updated)
- Uses the robust SQLite + FTS5 + Vector backend for hybrid search.
- Modernized to use LangChain for embedding generation.
- All original MCP tools are preserved for full functionality.
"""

import os, sys, json, re, math, sqlite3, hashlib, subprocess, asyncio
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

# --- Dependency Imports ---
# It is expected that these libraries are already installed.
# pip install mcp-fastmcp aiofiles langchain_community sentence-transformers numpy
from mcp.server.fastmcp import FastMCP
import aiofiles
from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np

# -------------------- Paths & Globals --------------------
mcp = FastMCP("hkc-memory")
base_dir = Path(__file__).resolve().parent
json_memory_path = base_dir / "companion_memory.json" # For migration and snapshotting
db_path = base_dir / "memory_index.db"
backup_dir = base_dir / "backups"
conversation_dir = base_dir / "conversations"
legend_path = base_dir / "ucmf_legend.txt"
memory_lock = asyncio.Lock()

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2" # Fast & light
EMBED_DIM = 384 # For the chosen model

# -------------------- UCMF Legend --------------------
UCMF_LEGEND = """\
UCMF (Ultra-Compact Memory Format)
Fields: id|t|who|what|why|whn|whr|tags|c
t ∈ {P,Proj,pref,int,rel,goal,note,Σ}
whn = YYYYMMDD or YYYYMMDDTHHMM; '-' for unknown
c = confidence 0..1
"""

# -------------------- DB Setup --------------------
def init_dirs():
    """Create necessary directories if they don't exist."""
    backup_dir.mkdir(exist_ok=True)
    conversation_dir.mkdir(exist_ok=True)
    if not legend_path.exists():
        legend_path.write_text(UCMF_LEGEND, encoding="utf-8")

def db_connect():
    """Connect to the SQLite database with optimized settings."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    return conn

def init_db():
    """Initialize the database schema."""
    conn = db_connect()
    cur = conn.cursor()
    # Fact table (normalized core)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS facts(
      id TEXT PRIMARY KEY,
      t TEXT, who TEXT, what TEXT, why TEXT,
      whn TEXT, whr TEXT, tags TEXT, c REAL DEFAULT 0.7,
      created_at TEXT, updated_at TEXT
    );
    """)
    # UCMF lines (fast pack)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS ucmf(
      id TEXT PRIMARY KEY,
      line TEXT NOT NULL
    );
    """)
    # FTS5 for sparse search
    cur.execute("""
    CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts
    USING fts5(id, who, what, why, tags, content='facts', content_rowid='rowid');
    """)
    # Vectors (one row per fact id)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS vectors(
      id TEXT PRIMARY KEY,
      vec BLOB NOT NULL
    );
    """)
    # Simple metadata
    cur.execute("""
    CREATE TABLE IF NOT EXISTS meta(
      k TEXT PRIMARY KEY,
      v TEXT
    );
    """)
    conn.commit()
    conn.close()

def _now_iso():
    return datetime.now().isoformat()

def _canonical_id(payload: Dict[str, Any]) -> str:
    # Stable id from who|t|what key to deduplicate/upsert
    base = f"{payload.get('t','')}|{payload.get('who','')}|{payload.get('what','')}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()[:12]

# -------------------- Embeddings (LangChain Update & Offline support) --------------------
# Force offline to prevent any network calls in transformers/hf_hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _resolve_local_sbert_path() -> Optional[str]:
    """Find a local path for the SentenceTransformer model.
    Order of preference:
      1) HKC_EMBED_MODEL_PATH env var
      2) ./models/all-MiniLM-L6-v2 under this project
      3) The latest snapshot in the Hugging Face cache
    Returns a string path or None if not found.
    """
    # 1) explicit override
    p = os.getenv("HKC_EMBED_MODEL_PATH")
    if p and Path(p).exists():
        return p

    # 2) project-local models folder
    p2 = base_dir / "models" / "all-MiniLM-L6-v2"
    if p2.exists():
        return str(p2)

    # 3) Hugging Face cache snapshot
    hf_home = os.getenv("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    repo_snapshots = Path(hf_home) / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots"
    if repo_snapshots.exists():
        snaps = [d for d in repo_snapshots.iterdir() if d.is_dir()]
        if snaps:
            snaps.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            return str(snaps[0])

    return None


_local_model_path = _resolve_local_sbert_path()
if _local_model_path:
    _embedder = HuggingFaceEmbeddings(
        model_name=_local_model_path,              # local folder, not hub id
        model_kwargs={"local_files_only": True},  # never hit the network
    )
else:
    # Fallback: use hub ID but still force local-only; will fail if not cached
    _embedder = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_NAME,
        model_kwargs={"local_files_only": True},
    )
def embed_text(s: str) -> np.ndarray:
    """Embeds a single string using the global LangChain embedder."""
    v = _embedder.embed_query(s)
    return np.array(v, dtype="float32")

def np_to_blob(vec: np.ndarray) -> bytes:
    return vec.tobytes(order="C")

def blob_to_np(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="float32")

# -------------------- Migration from JSON --------------------
def ensure_json_memory_exists():
    if not json_memory_path.exists():
        initial = {
            "name": "AI Companion", "role": "Trusted AI companion",
            "autonomous_memories": { "core_identity": [], "relationships": [], "interests": [],
                                     "goals": [], "preferences": [], "experiences": [] },
            "conversation_history": {"session_summaries": []},
            "self_awareness": {"memory_management_log": []},
        }
        json_memory_path.write_text(json.dumps(initial, indent=2), encoding="utf-8")

def migrate_json_to_db():
    """One-time import of JSON memories into the new database structure."""
    ensure_json_memory_exists()
    conn = db_connect(); cur = conn.cursor()
    cur.execute("SELECT v FROM meta WHERE k='json_migrated';")
    flag = cur.fetchone()
    if flag and flag[0] == "true":
        conn.close(); return

    print("[HKC] Migrating existing companion_memory.json to database...")
    data = json.loads(json_memory_path.read_text(encoding="utf-8"))
    
    # Use the main upsert function to ensure consistency
    auto = data.get("autonomous_memories", {})
    for cat, mems in auto.items():
        for m in mems:
            if not m.get("detail"): continue
            upsert_fact({
                "t": "note", "who": "User", "what": m.get("detail"),
                "why": m.get("reasoning", "-"), 
                "whn": (m.get("timestamp","")[:16].replace(":","").replace("-","").replace("T","T") or "-"),
                "whr": "-", "tags": f"{cat},memory", "c": m.get("importance", 0.7)
            })

    cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('json_migrated','true');")
    conn.commit(); conn.close()
    print(f"[HKC] JSON migration complete.")

# -------------------- Core Functions --------------------
def to_ucmf(payload: Dict[str, Any]) -> str:
    fid = payload["id"]
    return f"{fid}|{payload.get('t','-')}|{payload.get('who','-')}|{payload.get('what','-')}|{payload.get('why','-')}|{payload.get('whn','-')}|{payload.get('whr','-')}|{payload.get('tags','-')}|{payload.get('c',0.7)}"

def upsert_fact(payload: Dict[str, Any]):
    """Insert/Update a fact across all stores (facts, FTS, vectors, UCMF)."""
    fid = payload.get("id") or _canonical_id(payload)
    payload["id"] = fid
    now = _now_iso()
    
    conn = db_connect()
    try:
        cur = conn.cursor()
        cur.execute("""
        INSERT INTO facts(id,t,who,what,why,whn,whr,tags,c,created_at,updated_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(id) DO UPDATE SET
          t=excluded.t, who=excluded.who, what=excluded.what, why=excluded.why,
          whn=excluded.whn, whr=excluded.whr, tags=excluded.tags, c=excluded.c,
          updated_at=excluded.updated_at;
        """, (fid, payload.get("t"), payload.get("who"), payload.get("what"), payload.get("why"),
              payload.get("whn"), payload.get("whr"), payload.get("tags"), payload.get("c",0.7), now, now))
        
        # FTS
        cur.execute("INSERT INTO facts_fts(rowid,id,who,what,why,tags) SELECT rowid,id,who,what,why,tags FROM facts WHERE id=?;", (fid,))
        
        # Vector
        vec_text = " ".join(filter(None, [payload.get("who",""), payload.get("what",""), payload.get("why",""), payload.get("tags","")]))
        v = embed_text(vec_text)
        cur.execute("INSERT OR REPLACE INTO vectors(id,vec) VALUES(?,?);", (fid, np_to_blob(v)))
        
        # UCMF
        cur.execute("INSERT OR REPLACE INTO ucmf(id,line) VALUES(?,?);", (fid, to_ucmf(payload)))
        conn.commit()
    finally:
        conn.close()
        
    return fid

def search_hybrid(query: str, tags: Optional[List[str]] = None, k: int = 8) -> List[Dict[str, Any]]:
    """Hybrid retriever: FTS shortlist -> semantic refinement."""
    tags = tags or []
    conn = db_connect()
    cur = conn.cursor()

    # 1) FTS shortlist (sparse keyword search)
    tag_filter = " ".join(tags)
    fts_q = (query + " " + tag_filter).strip()
    cur.execute("""SELECT f.id, f.t, f.who, f.what, f.why, f.whn, f.whr, f.tags, f.c
                   FROM facts f JOIN facts_fts ff ON ff.rowid = f.rowid
                   WHERE facts_fts MATCH ? LIMIT 64;""", (fts_q,))
    rows = cur.fetchall()
    if not rows:
        # Fallback to recent items if FTS yields nothing
        cur.execute("SELECT id,t,who,what,why,whn,whr,tags,c FROM facts ORDER BY updated_at DESC LIMIT 64;")
        rows = cur.fetchall()

    # 2) Semantic refinement on the shortlist
    vecs = {r[0]: blob_to_np(vb[0]) for r in rows if (vb := cur.execute("SELECT vec FROM vectors WHERE id=?;", (r[0],)).fetchone())}
    conn.close()

    # Embed query and score results
    qv = embed_text(query)
    scored = []
    for r in rows:
        fid, t, who, what, why, whn, whr, ttags, c = r
        sv = vecs.get(fid)
        if sv is None: continue
        
        sim = float(np.dot(qv, sv))
        sparse_bonus = 0.1 * sum(1 for tg in tags if tg and tg in (ttags or ""))
        score = 0.7 * sim + 0.3 * (c or 0.7) + sparse_bonus
        
        scored.append((score, {
            "id": fid, "t": t, "who": who, "what": what, "why": why,
            "whn": whn, "whr": whr, "tags": ttags, "c": c
        }))
    
    scored.sort(key=lambda x: x[0], reverse=True)
    top = [d for _, d in scored[:k]]

    # Attach UCMF lines for final output
    conn = db_connect()
    cur = conn.cursor()
    for d in top:
        cur.execute("SELECT line FROM ucmf WHERE id=?;", (d["id"],))
        row = cur.fetchone()
        d["ucmf"] = row[0] if row else to_ucmf(d)
    conn.close()
    
    return top

def pack_ucmf_block(facts: List[Dict[str, Any]], max_lines: int = 40) -> str:
    """Formats a list of facts into a UCMF block for a system prompt."""
    facts = facts[:max_lines]
    lines = [f["ucmf"] for f in facts]
    return "SYSTEM: You can read UCMF (see legend). Prefer newest; on conflicts, use highest c and latest whn.\n" + \
           UCMF_LEGEND + "\n" + "\n".join(lines)


# -------------------- Startup Init --------------------
init_dirs()
init_db()
migrate_json_to_db()

# -------------------- MCP TOOLS --------------------
@mcp.tool()
async def save_memory(memory_detail: str, category: str, importance: float, reasoning: str = "", who: str = "User") -> str:
    """Saves a memory to the HKC store and snapshots to the legacy JSON file."""
    async with memory_lock:
        payload = {
            "t":"note", "who":who, "what":memory_detail, "why":reasoning,
            "whn": datetime.now().strftime("%Y%m%dT%H%M"), "whr":"-",
            "tags": f"{category},memory", "c": float(importance)
        }
        fid = upsert_fact(payload)
        return f"OK: saved memory with ID {fid}."

@mcp.tool()
async def retrieve_memories(context_keywords: List[str], categories: List[str] = [], limit: int = 10) -> str:
    """Retrieves relevant memories using hybrid search."""
    query = " ".join(context_keywords)
    results = search_hybrid(query, tags=categories, k=limit)
    return json.dumps({"retrieved": len(results), "facts": results}, indent=2)

@mcp.tool()
async def pack_context(context_keywords: List[str], categories: List[str] = [], max_lines: int = 40) -> str:
    """Retrieves memories and formats them into a compact UCMF block for system prompts."""
    query = " ".join(context_keywords)
    results = search_hybrid(query, tags=categories, k=max_lines)
    return pack_ucmf_block(results, max_lines=max_lines)

@mcp.tool()
async def get_memory_stats() -> str:
    """Returns statistics about the memory store."""
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(1) FROM facts;")
    total = cur.fetchone()[0]
    cur.execute("SELECT t, COUNT(1) FROM facts GROUP BY t ORDER BY COUNT(1) DESC;")
    by_type = dict(cur.fetchall())
    conn.close()
    return json.dumps({"total_facts": total, "by_type": by_type, "db_path": str(db_path)}, indent=2)
    
@mcp.tool()
async def optimize_memories(aggressive: bool = False) -> str:
    """Prunes the memory store by removing low-confidence or old entries."""
    conn = db_connect()
    cur = conn.cursor()
    thresh = 0.3 if aggressive else 0.1
    cur.execute("SELECT COUNT(1) FROM facts;")
    before_count = cur.fetchone()[0]
    
    cur.execute("DELETE FROM facts WHERE c < ?;", (thresh,))
    
    cur.execute("SELECT COUNT(1) FROM facts;")
    after_count = cur.fetchone()[0]

    # Clean associated tables
    cur.execute("DELETE FROM vectors WHERE id NOT IN (SELECT id FROM facts);")
    cur.execute("DELETE FROM ucmf WHERE id NOT IN (SELECT id FROM facts);")
    cur.execute("DELETE FROM facts_fts WHERE id NOT IN (SELECT id FROM facts);")
    
    conn.commit()
    conn.close()
    removed_count = before_count - after_count
    return f"Optimization run complete. Removed {removed_count} facts below confidence threshold {thresh}."


# -------------------- Server main --------------------
if __name__ == "__main__":
    try:
        print("[HKC] Starting HKC Memory Server (v3)...")
        import asyncio
        asyncio.run(mcp.run())
    except KeyboardInterrupt:
        print("\n[HKC] Server stopped.")
