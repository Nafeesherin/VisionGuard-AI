"""
VisionGuard AI — Programmatic Top-Down Warehouse Vector Asset Generator (Phase 3).

Generates polished, reusable SVG vector illustrations for all warehouse objects
and converts them into transparent RGBA PNGs for Pillow composition:

Batch 1 (Core Dynamic Objects):
- Forklift (`forklift_top.svg` -> `assets/forklifts/forklift_top.png`)
- Worker (`worker_top.svg` -> `assets/workers/worker_top.png`)
- Pallet (`pallet_top.svg` -> `assets/pallets/pallet_top.png`)

Batch 2 (Environment & Infrastructure):
- Storage Rack (`rack_top.svg` -> `assets/racks/rack_top.png`)
- Warehouse Floor (`warehouse_floor.svg` -> `assets/backgrounds/warehouse_floor.png`)
- Safety Zone (`safety_zone.svg` -> `assets/safety_zones/safety_zone.png`)

Important: Existing files are NEVER silently overwritten unless `overwrite=True`.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from engine.image_renderer import ASSETS_DIR, REQUIRED_ASSETS

SVG_DIR = ASSETS_DIR / "svg"


@dataclass(frozen=True)
class VectorAssetSpec:
    """Maps a logical asset key to its SVG source path, PNG output path, and size."""

    key: str
    svg_filename: str
    png_relative_path: Path
    png_width: int
    png_height: int
    builder: Callable[[], str]


# ---------------------------------------------------------------------------
# Batch 1: Forklift, Worker, and Pallet (Top-Down Vector SVGs)
# ---------------------------------------------------------------------------


def build_forklift_svg() -> str:
    """
    Build a detailed top-down industrial counterbalance forklift (512x512 viewBox).
    Oriented facing RIGHT (+X = 0 degrees), with transparent background.
    """
    return """<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
  <defs>
    <linearGradient id="fkBodyGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#D97706"/>
      <stop offset="45%" stop-color="#F59E0B"/>
      <stop offset="100%" stop-color="#FBBF24"/>
    </linearGradient>
    <linearGradient id="fkCounterweight" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#1F2937"/>
      <stop offset="65%" stop-color="#374151"/>
      <stop offset="100%" stop-color="#4B5563"/>
    </linearGradient>
    <linearGradient id="fkForkSteel" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#64748B"/>
      <stop offset="55%" stop-color="#94A3B8"/>
      <stop offset="100%" stop-color="#CBD5E1"/>
    </linearGradient>
    <filter id="fkShadow" x="-10%" y="-10%" width="120%" height="120%">
      <feDropShadow dx="0" dy="6" stdDeviation="6" flood-color="#0F172A" flood-opacity="0.32"/>
    </filter>
  </defs>

  <g filter="url(#fkShadow)">
    <!-- Rear and front heavy-duty treaded rubber tires -->
    <!-- Rear-left tire -->
    <rect x="66" y="128" width="66" height="32" rx="8" fill="#111827" stroke="#030712" stroke-width="2"/>
    <path d="M76 128 v32 M90 128 v32 M104 128 v32 M118 128 v32" stroke="#374151" stroke-width="2"/>
    <!-- Rear-right tire -->
    <rect x="66" y="352" width="66" height="32" rx="8" fill="#111827" stroke="#030712" stroke-width="2"/>
    <path d="M76 352 v32 M90 352 v32 M104 352 v32 M118 352 v32" stroke="#374151" stroke-width="2"/>

    <!-- Front-left drive tire -->
    <rect x="242" y="114" width="84" height="38" rx="9" fill="#111827" stroke="#030712" stroke-width="2"/>
    <path d="M254 114 v38 M270 114 v38 M286 114 v38 M302 114 v38 M316 114 v38" stroke="#374151" stroke-width="2.2"/>
    <!-- Front-right drive tire -->
    <rect x="242" y="360" width="84" height="38" rx="9" fill="#111827" stroke="#030712" stroke-width="2"/>
    <path d="M254 360 v38 M270 360 v38 M286 360 v38 M302 360 v38 M316 360 v38" stroke="#374151" stroke-width="2.2"/>

    <!-- Steel forks extending right -->
    <path d="M350 182 L478 184 L488 192 L488 202 L478 210 L350 212 Z" fill="url(#fkForkSteel)" stroke="#334155" stroke-width="2.5"/>
    <path d="M350 300 L478 302 L488 310 L488 320 L478 328 L350 330 Z" fill="url(#fkForkSteel)" stroke="#334155" stroke-width="2.5"/>
    <!-- Fork heels & tapered tip bevel highlights -->
    <rect x="350" y="182" width="32" height="30" fill="#475569" stroke="#334155" stroke-width="2"/>
    <rect x="350" y="300" width="32" height="30" fill="#475569" stroke="#334155" stroke-width="2"/>
    <line x1="448" y1="197" x2="484" y2="197" stroke="#E2E8F0" stroke-width="2" opacity="0.7"/>
    <line x1="448" y1="315" x2="484" y2="315" stroke="#E2E8F0" stroke-width="2" opacity="0.7"/>

    <!-- Load backrest & fork carriage -->
    <rect x="334" y="156" width="20" height="200" rx="4" fill="#1E293B" stroke="#0F172A" stroke-width="2.5"/>
    <line x1="340" y1="172" x2="340" y2="340" stroke="#64748B" stroke-width="2"/>
    <rect x="314" y="148" width="22" height="216" rx="5" fill="#334155" stroke="#0F172A" stroke-width="2.5"/>
    <!-- Twin hydraulic lift cylinders -->
    <circle cx="325" cy="184" r="9" fill="#94A3B8" stroke="#1E293B" stroke-width="2.5"/>
    <circle cx="325" cy="328" r="9" fill="#94A3B8" stroke="#1E293B" stroke-width="2.5"/>
    <rect x="316" y="242" width="22" height="28" rx="4" fill="#475569" stroke="#0F172A" stroke-width="2"/>

    <!-- Main chassis body -->
    <path d="M96 150 L294 146 Q316 146 318 172 L318 340 Q316 366 294 366 L96 362 Q52 356 44 316 L44 196 Q52 156 96 150 Z"
          fill="url(#fkBodyGrad)" stroke="#78350F" stroke-width="3"/>

    <!-- Curved rear counterweight with radiator grille louvers -->
    <path d="M98 152 Q52 162 46 204 L46 308 Q52 350 98 360 L124 356 L124 156 Z"
          fill="url(#fkCounterweight)" stroke="#111827" stroke-width="3"/>
    <g stroke="#6B7280" stroke-width="3" stroke-linecap="round">
      <line x1="64" y1="210" x2="104" y2="210"/>
      <line x1="60" y1="228" x2="104" y2="228"/>
      <line x1="58" y1="246" x2="104" y2="246"/>
      <line x1="58" y1="264" x2="104" y2="264"/>
      <line x1="60" y1="282" x2="104" y2="282"/>
      <line x1="64" y1="300" x2="104" y2="300"/>
    </g>

    <!-- Operator cabin floor & recessed dark interior -->
    <rect x="134" y="170" width="144" height="172" rx="14" fill="#1E293B" stroke="#0F172A" stroke-width="2.5"/>
    <!-- Textured rubber floor mat -->
    <rect x="148" y="184" width="118" height="144" rx="10" fill="#0F172A"/>
    <!-- Operator seat & backrest -->
    <rect x="150" y="214" width="56" height="84" rx="12" fill="#334155" stroke="#475569" stroke-width="2"/>
    <rect x="144" y="220" width="20" height="72" rx="7" fill="#475569"/>
    <!-- Steering column, steering wheel & hydraulic levers -->
    <rect x="234" y="246" width="32" height="20" rx="5" fill="#475569"/>
    <circle cx="240" cy="256" r="24" fill="none" stroke="#94A3B8" stroke-width="6"/>
    <circle cx="240" cy="256" r="7" fill="#CBD5E1"/>
    <line x1="240" y1="256" x2="220" y2="242" stroke="#94A3B8" stroke-width="4"/>
    <line x1="240" y1="256" x2="220" y2="270" stroke="#94A3B8" stroke-width="4"/>
    <!-- Control levers -->
    <circle cx="256" cy="298" r="5" fill="#EF4444"/>
    <circle cx="256" cy="314" r="5" fill="#F59E0B"/>

    <!-- Overhead ROPS safety cage bars (top-down grid) -->
    <g fill="none" stroke="#111827" stroke-linecap="round">
      <rect x="128" y="164" width="158" height="184" rx="16" stroke-width="9"/>
      <line x1="158" y1="168" x2="158" y2="344" stroke-width="6"/>
      <line x1="194" y1="168" x2="194" y2="344" stroke-width="6"/>
      <line x1="230" y1="168" x2="230" y2="344" stroke-width="6"/>
      <line x1="264" y1="168" x2="264" y2="344" stroke-width="6"/>
    </g>
    <!-- Subtle highlight on ROPS frame -->
    <rect x="128" y="164" width="158" height="184" rx="16" fill="none" stroke="#4B5563" stroke-width="2"/>

    <!-- Rear warning beacon & front LED headlights -->
    <circle cx="122" cy="256" r="11" fill="#F97316" stroke="#7C2D12" stroke-width="2.5"/>
    <circle cx="122" cy="256" r="5" fill="#FDE68A"/>
    <rect x="284" y="168" width="12" height="18" rx="3" fill="#FEF08A" stroke="#713F12" stroke-width="1.5"/>
    <rect x="284" y="326" width="12" height="18" rx="3" fill="#FEF08A" stroke="#713F12" stroke-width="1.5"/>
  </g>
</svg>
"""


def build_worker_svg() -> str:
    """
    Build a detailed top-down warehouse worker wearing a high-visibility safety vest
    and hard hat (256x256 viewBox), transparent background. Facing RIGHT (+X = 0 deg).
    """
    return """<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <defs>
    <radialGradient id="wkHelmetGrad" cx="42%" cy="40%" r="58%">
      <stop offset="0%" stop-color="#FEF08A"/>
      <stop offset="55%" stop-color="#FACC15"/>
      <stop offset="100%" stop-color="#CA8A04"/>
    </radialGradient>
    <linearGradient id="wkVestGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#A3E635"/>
      <stop offset="50%" stop-color="#84CC16"/>
      <stop offset="100%" stop-color="#65A30D"/>
    </linearGradient>
    <filter id="wkShadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="5" stdDeviation="5" flood-color="#0F172A" flood-opacity="0.35"/>
    </filter>
  </defs>

  <g filter="url(#wkShadow)">
    <!-- Steel-toe work boots slightly visible beneath stride -->
    <ellipse cx="144" cy="96" rx="22" ry="12" fill="#1E293B" stroke="#0F172A" stroke-width="2"/>
    <ellipse cx="122" cy="160" rx="22" ry="12" fill="#1E293B" stroke="#0F172A" stroke-width="2"/>

    <!-- Arms in dark navy work shirt reaching slightly forward -->
    <path d="M104 60 Q146 54 176 74 Q184 82 176 92 Q152 84 114 88 Z"
          fill="#1E3A5F" stroke="#0F172A" stroke-width="2.5"/>
    <path d="M104 196 Q146 202 176 182 Q184 174 176 164 Q152 172 114 168 Z"
          fill="#1E3A5F" stroke="#0F172A" stroke-width="2.5"/>

    <!-- Protective work gloves / hands -->
    <circle cx="178" cy="83" r="11" fill="#FDBA74" stroke="#7C2D12" stroke-width="2"/>
    <circle cx="178" cy="173" r="11" fill="#FDBA74" stroke="#7C2D12" stroke-width="2"/>

    <!-- Torso / shoulders wearing high-visibility safety vest -->
    <path d="M84 68 Q128 54 152 78 Q166 128 152 178 Q128 202 84 188 Q68 128 84 68 Z"
          fill="url(#wkVestGrad)" stroke="#365314" stroke-width="3"/>

    <!-- Reflective silver safety strips across shoulders & back -->
    <path d="M90 78 L144 82 L144 95 L88 92 Z" fill="#F1F5F9" stroke="#94A3B8" stroke-width="1.2"/>
    <path d="M88 164 L144 161 L144 174 L90 178 Z" fill="#F1F5F9" stroke="#94A3B8" stroke-width="1.2"/>
    <rect x="80" y="92" width="16" height="72" rx="4" fill="#F1F5F9" stroke="#94A3B8" stroke-width="1.2"/>

    <!-- Collar / neck shadow -->
    <circle cx="122" cy="128" r="46" fill="#0F172A" opacity="0.22"/>

    <!-- Top-down Safety Hard Hat (brim facing slightly forward +X) -->
    <ellipse cx="128" cy="128" rx="46" ry="42" fill="#EAB308" stroke="#713F12" stroke-width="3"/>
    <!-- Front visor peak -->
    <path d="M158 98 Q182 128 158 158 L148 150 Q164 128 148 106 Z"
          fill="#FACC15" stroke="#713F12" stroke-width="2"/>
    <!-- Hard hat dome -->
    <ellipse cx="124" cy="128" rx="38" ry="36" fill="url(#wkHelmetGrad)" stroke="#854D0E" stroke-width="2"/>
    <!-- Central structural ridge rib -->
    <rect x="88" y="122" width="74" height="12" rx="6" fill="#FEF08A" stroke="#A16207" stroke-width="1.8"/>
    <!-- Specular shine -->
    <ellipse cx="114" cy="112" rx="14" ry="7" fill="#FFFFFF" opacity="0.45" transform="rotate(-18 114 112)"/>
  </g>
</svg>
"""


def build_pallet_svg() -> str:
    """
    Build a detailed top-down loaded wooden warehouse pallet (256x256 viewBox),
    with timber slats, cargo boxes, packing tape, and strapping bands.
    """
    return """<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <defs>
    <linearGradient id="plWood" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#B48454"/>
      <stop offset="50%" stop-color="#C99A6B"/>
      <stop offset="100%" stop-color="#A67647"/>
    </linearGradient>
    <linearGradient id="plBoxA" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#DFB98A"/>
      <stop offset="100%" stop-color="#C1945E"/>
    </linearGradient>
    <linearGradient id="plBoxB" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#D4A672"/>
      <stop offset="100%" stop-color="#AE7F4C"/>
    </linearGradient>
    <filter id="plShadow" x="-15%" y="-15%" width="130%" height="130%">
      <feDropShadow dx="0" dy="5" stdDeviation="5" flood-color="#0F172A" flood-opacity="0.32"/>
    </filter>
  </defs>

  <g filter="url(#plShadow)">
    <!-- Dark gaps and cross-bearers underneath deck planks -->
    <rect x="20" y="20" width="216" height="216" rx="4" fill="#4A321D"/>
    <rect x="28" y="22" width="22" height="212" fill="#6D4C2F"/>
    <rect x="117" y="22" width="22" height="212" fill="#6D4C2F"/>
    <rect x="206" y="22" width="22" height="212" fill="#6D4C2F"/>

    <!-- Horizontal wooden deck planks -->
    <g fill="url(#plWood)" stroke="#6B4423" stroke-width="2">
      <rect x="18" y="20" width="220" height="32" rx="2"/>
      <rect x="18" y="66" width="220" height="30" rx="2"/>
      <rect x="18" y="112" width="220" height="32" rx="2"/>
      <rect x="18" y="160" width="220" height="30" rx="2"/>
      <rect x="18" y="204" width="220" height="32" rx="2"/>
    </g>

    <!-- Subtle wood grain & nail heads on exposed plank edges -->
    <g fill="#475569" opacity="0.8">
      <circle cx="38" cy="36" r="2.2"/><circle cx="128" cy="36" r="2.2"/><circle cx="218" cy="36" r="2.2"/>
      <circle cx="38" cy="220" r="2.2"/><circle cx="128" cy="220" r="2.2"/><circle cx="218" cy="220" r="2.2"/>
    </g>

    <!-- Stacked corrugated cargo boxes (leaving wooden pallet slats clearly visible around rim) -->
    <!-- Box 1: Top-left -->
    <rect x="34" y="34" width="96" height="88" rx="4" fill="url(#plBoxA)" stroke="#784E24" stroke-width="2.5"/>
    <rect x="74" y="34" width="16" height="88" fill="#E9D5B5" opacity="0.72"/>
    <rect x="44" y="46" width="22" height="16" rx="2" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1"/>
    <line x1="48" y1="52" x2="62" y2="52" stroke="#334155" stroke-width="1.5"/>
    <line x1="48" y1="57" x2="58" y2="57" stroke="#64748B" stroke-width="1.5"/>

    <!-- Box 2: Top-right -->
    <rect x="134" y="38" width="88" height="84" rx="4" fill="url(#plBoxB)" stroke="#784E24" stroke-width="2.5"/>
    <rect x="134" y="72" width="88" height="14" fill="#E9D5B5" opacity="0.72"/>
    <rect x="188" y="48" width="24" height="16" rx="2" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1"/>
    <line x1="192" y1="54" x2="208" y2="54" stroke="#334155" stroke-width="1.5"/>
    <line x1="192" y1="59" x2="204" y2="59" stroke="#64748B" stroke-width="1.5"/>

    <!-- Box 3: Bottom-left -->
    <rect x="36" y="128" width="84" height="92" rx="4" fill="url(#plBoxB)" stroke="#784E24" stroke-width="2.5"/>
    <rect x="71" y="128" width="14" height="92" fill="#E9D5B5" opacity="0.72"/>

    <!-- Box 4: Bottom-right (smaller wrapped crate) -->
    <rect x="126" y="128" width="96" height="90" rx="4" fill="url(#plBoxA)" stroke="#784E24" stroke-width="2.5"/>
    <rect x="126" y="166" width="96" height="14" fill="#E9D5B5" opacity="0.72"/>

    <!-- Industrial polypropylene strapping bands holding the cargo load -->
    <rect x="22" y="88" width="212" height="5" fill="#1E293B" opacity="0.78"/>
    <rect x="22" y="168" width="212" height="5" fill="#1E293B" opacity="0.78"/>
    <rect x="98" y="22" width="5" height="212" fill="#1E293B" opacity="0.78"/>
    <rect x="166" y="22" width="5" height="212" fill="#1E293B" opacity="0.78"/>
  </g>
</svg>
"""


# ---------------------------------------------------------------------------
# Batch 2: Storage Rack, Warehouse Floor, and Safety-Zone Overlay
# ---------------------------------------------------------------------------


def build_rack_svg() -> str:
    """
    Build a detailed top-down industrial storage rack bay (512x192 viewBox)
    with blue steel uprights, orange beams, wire decking, and stored pallets.
    """
    return """<svg xmlns="http://www.w3.org/2000/svg" width="512" height="192" viewBox="0 0 512 192">
  <defs>
    <pattern id="rkMesh" width="16" height="16" patternUnits="userSpaceOnUse">
      <path d="M 16 0 L 0 0 0 16" fill="none" stroke="#64748B" stroke-width="1" opacity="0.45"/>
    </pattern>
    <linearGradient id="rkBeam" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FB923C"/>
      <stop offset="50%" stop-color="#EA580C"/>
      <stop offset="100%" stop-color="#C2410C"/>
    </linearGradient>
    <filter id="rkShadow" x="-6%" y="-12%" width="112%" height="124%">
      <feDropShadow dx="0" dy="5" stdDeviation="5" flood-color="#0F172A" flood-opacity="0.35"/>
    </filter>
  </defs>

  <g filter="url(#rkShadow)">
    <!-- Dark rack interior floor & steel wire mesh deck -->
    <rect x="16" y="18" width="480" height="156" rx="4" fill="#1E293B" stroke="#0F172A" stroke-width="2"/>
    <rect x="24" y="26" width="464" height="140" fill="url(#rkMesh)"/>

    <!-- Stored goods / pallets sitting inside the 3 rack bays -->
    <!-- Bay 1: Twin wooden crates -->
    <rect x="34" y="34" width="64" height="124" rx="3" fill="#C99A6B" stroke="#784E24" stroke-width="2"/>
    <rect x="42" y="44" width="48" height="46" rx="2" fill="#DFB98A" stroke="#784E24" stroke-width="1.5"/>
    <rect x="42" y="102" width="48" height="46" rx="2" fill="#D4A672" stroke="#784E24" stroke-width="1.5"/>
    <rect x="108" y="36" width="56" height="120" rx="3" fill="#3B82F6" stroke="#1E3A8A" stroke-width="2"/>
    <line x1="118" y1="48" x2="154" y2="48" stroke="#93C5FD" stroke-width="3"/>
    <line x1="118" y1="144" x2="154" y2="144" stroke="#93C5FD" stroke-width="3"/>

    <!-- Bay 2: Shrink-wrapped industrial pallet & dark totes -->
    <rect x="184" y="34" width="72" height="124" rx="3" fill="#E2E8F0" stroke="#64748B" stroke-width="2"/>
    <rect x="192" y="42" width="56" height="108" rx="2" fill="#CBD5E1" stroke="#94A3B8" stroke-width="1.5"/>
    <line x1="192" y1="42" x2="248" y2="150" stroke="#F8FAFC" stroke-width="3" opacity="0.65"/>
    <rect x="266" y="38" width="62" height="54" rx="3" fill="#D4A672" stroke="#784E24" stroke-width="2"/>
    <rect x="266" y="100" width="62" height="54" rx="3" fill="#C1945E" stroke="#784E24" stroke-width="2"/>

    <!-- Bay 3: Heavy boxes & strapped unit load -->
    <rect x="348" y="34" width="68" height="124" rx="3" fill="#B48454" stroke="#784E24" stroke-width="2"/>
    <rect x="356" y="42" width="52" height="108" rx="2" fill="#DFB98A" stroke="#784E24" stroke-width="1.5"/>
    <rect x="356" y="90" width="52" height="12" fill="#F8FAFC" opacity="0.65"/>
    <rect x="424" y="36" width="54" height="120" rx="3" fill="#475569" stroke="#1E293B" stroke-width="2"/>
    <rect x="432" y="46" width="38" height="44" rx="2" fill="#64748B"/>
    <rect x="432" y="102" width="38" height="44" rx="2" fill="#64748B"/>

    <!-- Horizontal orange steel load beams (front & back edges) -->
    <rect x="12" y="14" width="488" height="16" rx="2" fill="url(#rkBeam)" stroke="#9A3412" stroke-width="2"/>
    <rect x="12" y="162" width="488" height="16" rx="2" fill="url(#rkBeam)" stroke="#9A3412" stroke-width="2"/>
    <!-- Cross-tie braces -->
    <rect x="168" y="18" width="10" height="156" fill="#334155" stroke="#0F172A" stroke-width="1.5"/>
    <rect x="334" y="18" width="10" height="156" fill="#334155" stroke="#0F172A" stroke-width="1.5"/>

    <!-- Heavy-duty blue steel upright frame posts with anchor bolts -->
    <g fill="#1D4ED8" stroke="#1E3A8A" stroke-width="2">
      <rect x="8" y="8" width="22" height="26" rx="3"/>
      <rect x="8" y="158" width="22" height="26" rx="3"/>
      <rect x="162" y="8" width="22" height="26" rx="3"/>
      <rect x="162" y="158" width="22" height="26" rx="3"/>
      <rect x="328" y="8" width="22" height="26" rx="3"/>
      <rect x="328" y="158" width="22" height="26" rx="3"/>
      <rect x="482" y="8" width="22" height="26" rx="3"/>
      <rect x="482" y="158" width="22" height="26" rx="3"/>
    </g>
    <!-- Steel bolt dots on upright caps -->
    <g fill="#93C5FD">
      <circle cx="19" cy="21" r="3"/><circle cx="19" cy="171" r="3"/>
      <circle cx="173" cy="21" r="3"/><circle cx="173" cy="171" r="3"/>
      <circle cx="339" cy="21" r="3"/><circle cx="339" cy="171" r="3"/>
      <circle cx="493" cy="21" r="3"/><circle cx="493" cy="171" r="3"/>
    </g>
  </g>
</svg>
"""


def build_warehouse_floor_svg() -> str:
    """
    Build a top-down industrial concrete warehouse floor (1280x720 viewBox)
    with subtle concrete slab texture, expansion joints, pedestrian walkway
    stripes, and clean safety aisle lines (no text or watermarks).
    """
    return """<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <radialGradient id="flLighting" cx="50%" cy="48%" r="70%">
      <stop offset="0%" stop-color="#CBD5E1"/>
      <stop offset="70%" stop-color="#B8C4D0"/>
      <stop offset="100%" stop-color="#9EABB8"/>
    </radialGradient>
    <!-- Concrete expansion joint grid + subtle speckle -->
    <pattern id="flConcrete" width="160" height="160" patternUnits="userSpaceOnUse">
      <rect width="160" height="160" fill="none" stroke="#94A3B8" stroke-width="1.5" opacity="0.48"/>
      <circle cx="24" cy="36" r="1.4" fill="#64748B" opacity="0.22"/>
      <circle cx="78" cy="18" r="1.1" fill="#475569" opacity="0.18"/>
      <circle cx="132" cy="54" r="1.5" fill="#64748B" opacity="0.20"/>
      <circle cx="46" cy="112" r="1.2" fill="#475569" opacity="0.22"/>
      <circle cx="114" cy="134" r="1.6" fill="#64748B" opacity="0.18"/>
      <circle cx="144" cy="92" r="1.0" fill="#F8FAFC" opacity="0.25"/>
      <circle cx="62" cy="76" r="1.2" fill="#F8FAFC" opacity="0.20"/>
    </pattern>
    <!-- Diagonal industrial safety border pattern for staging edges -->
    <pattern id="flPedestrian" width="28" height="28" patternUnits="userSpaceOnUse">
      <rect width="28" height="14" fill="#EAB308" opacity="0.45"/>
    </pattern>
  </defs>

  <!-- Base polished concrete floor + slab pattern -->
  <rect width="1280" height="720" fill="url(#flLighting)"/>
  <rect width="1280" height="720" fill="url(#flConcrete)"/>

  <!-- Subtle perimeter industrial wall curb -->
  <rect x="6" y="6" width="1268" height="708" fill="none" stroke="#475569" stroke-width="12"/>
  <rect x="14" y="14" width="1252" height="692" fill="none" stroke="#64748B" stroke-width="2" opacity="0.6"/>

  <!-- Main horizontal forklift transit aisle markings -->
  <line x1="48" y1="248" x2="1232" y2="248" stroke="#EAB308" stroke-width="5" opacity="0.72"/>
  <line x1="48" y1="472" x2="1232" y2="472" stroke="#EAB308" stroke-width="5" opacity="0.72"/>
  <line x1="48" y1="360" x2="1232" y2="360" stroke="#EAB308" stroke-width="3" stroke-dasharray="28 22" opacity="0.48"/>

  <!-- Subtle aisle directional chevron markers -->
  <g fill="none" stroke="#EAB308" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" opacity="0.42">
    <polyline points="300,295 322,308 300,321"/>
    <polyline points="640,295 662,308 640,321"/>
    <polyline points="980,295 1002,308 980,321"/>
    <polyline points="322,399 300,412 322,425"/>
    <polyline points="662,399 640,412 662,425"/>
    <polyline points="1002,399 980,412 1002,425"/>
  </g>

  <!-- Designated pedestrian walkway lane along bottom edge -->
  <rect x="48" y="624" width="1184" height="54" fill="#10B981" opacity="0.09"/>
  <line x1="48" y1="624" x2="1232" y2="624" stroke="#EAB308" stroke-width="4" opacity="0.75"/>
  <rect x="52" y="630" width="44" height="42" fill="url(#flPedestrian)"/>
  <rect x="1184" y="630" width="44" height="42" fill="url(#flPedestrian)"/>

  <!-- Corner staging bay L-brackets -->
  <g fill="none" stroke="#F8FAFC" stroke-width="3" opacity="0.45">
    <polyline points="60,96 60,60 96,60"/>
    <polyline points="1184,60 1220,60 1220,96"/>
  </g>
</svg>
"""


def build_safety_zone_svg() -> str:
    """
    Build a translucent yellow/orange hazard safety-zone overlay (512x512 viewBox)
    so underlying warehouse floor markings and objects remain clearly visible.
    """
    return """<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
  <defs>
    <pattern id="szHazardStripes" width="32" height="32" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="16" height="32" fill="#F59E0B" fill-opacity="0.72"/>
      <rect x="16" width="16" height="32" fill="#1F2937" fill-opacity="0.58"/>
    </pattern>
  </defs>

  <!-- Translucent amber-orange safety fill -->
  <rect x="14" y="14" width="484" height="484" rx="26"
        fill="#F59E0B" fill-opacity="0.22"/>

  <!-- Diagonal caution stripe frame around perimeter -->
  <rect x="14" y="14" width="484" height="484" rx="26"
        fill="none" stroke="url(#szHazardStripes)" stroke-width="16"/>

  <!-- Crisp inner orange dashed safety ring -->
  <rect x="34" y="34" width="444" height="444" rx="18"
        fill="none" stroke="#EA580C" stroke-width="4" stroke-dasharray="18 12" stroke-opacity="0.88"/>

  <!-- Subtle corner crosshairs -->
  <g stroke="#F59E0B" stroke-width="4" stroke-opacity="0.75" stroke-linecap="round">
    <line x1="56" y1="56" x2="86" y2="56"/><line x1="56" y1="56" x2="56" y2="86"/>
    <line x1="456" y1="56" x2="426" y2="56"/><line x1="456" y1="56" x2="456" y2="86"/>
    <line x1="56" y1="456" x2="86" y2="456"/><line x1="56" y1="456" x2="56" y2="426"/>
    <line x1="456" y1="456" x2="426" y2="456"/><line x1="456" y1="456" x2="456" y2="426"/>
  </g>
</svg>
"""


# Ordered so Batch 1 (forklift, worker, pallet) is built before Batch 2 (rack, floor, safety_zone).
VECTOR_ASSET_SPECS: tuple[VectorAssetSpec, ...] = (
    VectorAssetSpec(
        key="forklift",
        svg_filename="forklift_top.svg",
        png_relative_path=REQUIRED_ASSETS["forklift"],
        png_width=512,
        png_height=512,
        builder=build_forklift_svg,
    ),
    VectorAssetSpec(
        key="worker",
        svg_filename="worker_top.svg",
        png_relative_path=REQUIRED_ASSETS["worker"],
        png_width=256,
        png_height=256,
        builder=build_worker_svg,
    ),
    VectorAssetSpec(
        key="pallet",
        svg_filename="pallet_top.svg",
        png_relative_path=REQUIRED_ASSETS["pallet"],
        png_width=256,
        png_height=256,
        builder=build_pallet_svg,
    ),
    VectorAssetSpec(
        key="rack",
        svg_filename="rack_top.svg",
        png_relative_path=REQUIRED_ASSETS["rack"],
        png_width=512,
        png_height=192,
        builder=build_rack_svg,
    ),
    VectorAssetSpec(
        key="warehouse_floor",
        svg_filename="warehouse_floor.svg",
        png_relative_path=REQUIRED_ASSETS["warehouse_floor"],
        png_width=1280,
        png_height=720,
        builder=build_warehouse_floor_svg,
    ),
    VectorAssetSpec(
        key="safety_zone",
        svg_filename="safety_zone.svg",
        png_relative_path=REQUIRED_ASSETS["safety_zone"],
        png_width=512,
        png_height=512,
        builder=build_safety_zone_svg,
    ),
)


def save_svg_asset(
    spec: VectorAssetSpec,
    svg_dir: Path = SVG_DIR,
    overwrite: bool = False,
) -> tuple[Path, str]:
    """
    Write one SVG file to disk without silently overwriting existing files.

    Returns:
        Tuple of (svg_path, status) where status is 'created', 'overwritten', or 'skipped'.
    """
    svg_dir.mkdir(parents=True, exist_ok=True)
    svg_path = svg_dir / spec.svg_filename

    existed = svg_path.is_file()
    if existed and not overwrite:
        return svg_path, "skipped"

    svg_path.write_text(spec.builder(), encoding="utf-8")
    return svg_path, ("overwritten" if existed else "created")



def convert_svg_to_png(
    svg_path: Path,
    png_path: Path,
    output_width: int,
    output_height: int,
    overwrite: bool = False,
) -> str:
    """Convert SVG to transparent RGBA PNG without Cairo."""

    if png_path.is_file() and not overwrite:
        return "skipped"

    existed = png_path.is_file()
    png_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import svg2png_py
        from io import BytesIO
        from PIL import Image

        # Read SVG source
        svg_text = svg_path.read_text(encoding="utf-8")

        # Initialize system fonts
        font_db = svg2png_py.FontDatabase.system()

        # Convert SVG into PNG bytes
        png_bytes = svg2png_py.svg_to_png(svg_text, font_db)

        # Load PNG and ensure RGBA transparency
        with Image.open(BytesIO(png_bytes)) as image:
            image = image.convert("RGBA")

            # Resize to requested output dimensions
            image = image.resize(
                (output_width, output_height),
                Image.Resampling.LANCZOS,
            )

            image.save(png_path, format="PNG")

    except Exception as exc:
        raise RuntimeError(
            f"Failed to convert SVG {svg_path} to PNG: {exc}"
        ) from exc

    return "overwritten" if existed else "created"

def generate_all_assets(
    assets_dir: Path = ASSETS_DIR,
    svg_dir: Path | None = None,
    overwrite: bool = False,
    convert_png: bool = True,
) -> dict[str, dict[str, str]]:
    """
    Generate all SVG source assets and optionally convert them to transparent PNGs.

    Args:
        assets_dir: Target root directory for PNG assets.
        svg_dir: Directory where intermediate reusable SVGs are stored.
            Defaults to `<assets_dir>/svg`.
        overwrite: When False (default), existing SVG/PNG files are preserved.
        convert_png: When True (default), renders PNG files for Pillow composition.

    Returns:
        Dictionary mapping each asset key to its paths and statuses.
    """
    resolved_svg_dir = svg_dir if svg_dir is not None else (assets_dir / "svg")
    results: dict[str, dict[str, str]] = {}

    for spec in VECTOR_ASSET_SPECS:
        svg_path, svg_status = save_svg_asset(
            spec=spec,
            svg_dir=resolved_svg_dir,
            overwrite=overwrite,
        )
        png_path = assets_dir / spec.png_relative_path

        if convert_png:
            png_status = convert_svg_to_png(
                svg_path=svg_path,
                png_path=png_path,
                output_width=spec.png_width,
                output_height=spec.png_height,
                overwrite=overwrite,
            )
        else:
            png_status = "not_requested"

        results[spec.key] = {
            "svg_path": str(svg_path),
            "svg_status": svg_status,
            "png_path": str(png_path),
            "png_status": png_status,
        }

    return results
