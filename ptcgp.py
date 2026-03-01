#!/usr/bin/env python3
"""
PTCG Pocket AI Meta Optimizer - Full Edition
=============================================
Usage:
  python3 ptcgp.py train            # Train for 8 hours
  python3 ptcgp.py train --quick    # Quick 5-gen test
  python3 ptcgp.py train --hours 2
  python3 ptcgp.py web              # Dashboard at http://localhost:5000
  python3 ptcgp.py both             # Train + dashboard together
  python3 ptcgp.py update           # Check for new cards only
"""

import sys, os, random, copy, time, json, sqlite3, argparse, re, threading
import urllib.request
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from collections import Counter, defaultdict
from enum import Enum

DB_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ptcgp_ai.db")
CARDS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cards.json")

# ─────────────────────────────────────────────────────────────
# LIVE CONTROL PANEL (thread-safe toggles)
# ─────────────────────────────────────────────────────────────

class Controls:
    """Shared mutable config with self-tuning meta-optimizer."""
    def __init__(self):
        self._lock = threading.Lock()
        self.population_size  = 60
        self.games_per_eval   = 30
        self.tournament_size  = 15
        self.elite_percent    = 0.20
        self.mutation_rate    = 0.12
        self.crossover_rate   = 0.70
        self.running          = True
        self.auto_tune        = True   # AI self-tunes parameters
        self._pending         = {}
        # Meta-optimizer state
        self._fitness_history = []     # (gen, best_fitness, avg_fitness, params_snapshot)
        self._tune_every      = 5      # tune every N generations
        self._last_tune_gen   = 0
        self._tune_log        = []     # log of what was changed and why

    def snapshot(self):
        with self._lock:
            return {k: v for k, v in self.__dict__.items()
                    if not k.startswith('_') and k != 'running'}

    def apply_pending(self):
        with self._lock:
            for k, v in self._pending.items():
                if hasattr(self, k):
                    setattr(self, k, v)
            self._pending.clear()

    def queue(self, **kwargs):
        with self._lock:
            self._pending.update(kwargs)

    def record_gen(self, gen, best_fitness, avg_fitness):
        """Record fitness data for meta-optimization."""
        with self._lock:
            self._fitness_history.append({
                'gen': gen,
                'best': best_fitness,
                'avg': avg_fitness,
                'pop': self.population_size,
                'games': self.games_per_eval,
                'mut': self.mutation_rate,
                'elite': self.elite_percent,
            })

    def auto_tune_params(self, gen, verbose=True):
        """Mathematically optimize parameters based on observed convergence rate."""
        with self._lock:
            if not self.auto_tune: return
            if gen - self._last_tune_gen < self._tune_every: return
            if len(self._fitness_history) < self._tune_every * 2: return
            self._last_tune_gen = gen

            hist = self._fitness_history
            recent = hist[-self._tune_every:]
            prior  = hist[-self._tune_every*2:-self._tune_every]

            # Improvement rate: slope of best fitness over recent window
            recent_slope = (recent[-1]['best'] - recent[0]['best']) / max(len(recent), 1)
            prior_slope  = (prior[-1]['best']  - prior[0]['best'])  / max(len(prior), 1)

            # Diversity: gap between best and avg (high gap = good diversity)
            recent_diversity = recent[-1]['best'] - recent[-1]['avg']

            changes = []

            # --- Mutation rate tuning ---
            # If improvement stalled (slope near 0), increase mutation to escape local optima
            # If improving well, reduce mutation slightly for refinement
            if recent_slope < 0.001:
                new_mut = min(0.35, self.mutation_rate * 1.25)
                if new_mut != self.mutation_rate:
                    changes.append(f"mutation {self.mutation_rate:.3f}→{new_mut:.3f} (stalled, need diversity)")
                    self.mutation_rate = round(new_mut, 3)
            elif recent_slope > 0.01 and self.mutation_rate > 0.08:
                new_mut = max(0.05, self.mutation_rate * 0.90)
                changes.append(f"mutation {self.mutation_rate:.3f}→{new_mut:.3f} (converging well, refine)")
                self.mutation_rate = round(new_mut, 3)

            # --- Population size tuning ---
            # If diversity is low (best ≈ avg), more population helps explore
            # If diversity is healthy and improving, population is fine
            if recent_diversity < 0.02 and self.population_size < 120:
                new_pop = min(120, self.population_size + 10)
                changes.append(f"population {self.population_size}→{new_pop} (low diversity)")
                self.population_size = new_pop
            elif recent_diversity > 0.15 and self.population_size > 40 and recent_slope < 0.002:
                # High diversity but not improving = too many random decks, tighten up
                new_pop = max(40, self.population_size - 10)
                changes.append(f"population {self.population_size}→{new_pop} (high diversity, low gain)")
                self.population_size = new_pop

            # --- Games per eval tuning ---
            # More games = more accurate fitness but slower. Worth it if top decks are close together.
            top_fitness = recent[-1]['best']
            if top_fitness > 0.75 and self.games_per_eval < 60:
                # Endgame: need more accuracy to distinguish close decks
                new_g = min(60, self.games_per_eval + 5)
                changes.append(f"games {self.games_per_eval}→{new_g} (high fitness, need precision)")
                self.games_per_eval = new_g
            elif top_fitness < 0.55 and self.games_per_eval > 15:
                # Early search phase: speed > precision
                new_g = max(15, self.games_per_eval - 5)
                changes.append(f"games {self.games_per_eval}→{new_g} (early phase, speed up)")
                self.games_per_eval = new_g

            # --- Elite percent tuning ---
            # Improvement accelerating vs prior window → elites are good, keep more
            # Improvement decelerating → elites might be too dominant, reduce
            if recent_slope > prior_slope * 1.5 and self.elite_percent < 0.30:
                new_e = min(0.30, self.elite_percent + 0.02)
                changes.append(f"elite% {self.elite_percent:.2f}→{new_e:.2f} (accelerating)")
                self.elite_percent = round(new_e, 2)
            elif recent_slope < prior_slope * 0.5 and self.elite_percent > 0.10:
                new_e = max(0.10, self.elite_percent - 0.02)
                changes.append(f"elite% {self.elite_percent:.2f}→{new_e:.2f} (decelerating, more diversity)")
                self.elite_percent = round(new_e, 2)

            if changes:
                entry = f"Gen {gen}: " + " | ".join(changes)
                self._tune_log.append(entry)
                if verbose:
                    print(f"\n  🤖 AUTO-TUNE: {entry}\n")
            else:
                if verbose:
                    print(f"\n  🤖 AUTO-TUNE Gen {gen}: parameters optimal, no changes needed\n")

CTRL = Controls()

# ─────────────────────────────────────────────────────────────
# CARD DATABASE — loaded from cards.json, deduped by name
# ─────────────────────────────────────────────────────────────

class EnergyType(Enum):
    FIRE="Fire"; WATER="Water"; GRASS="Grass"; LIGHTNING="Lightning"
    PSYCHIC="Psychic"; FIGHTING="Fighting"; DARKNESS="Darkness"
    METAL="Metal"; DRAGON="Dragon"; COLORLESS="Colorless"
    FAIRY="Fairy"; NONE="None"

class CardType(Enum):
    POKEMON="Pokemon"; TRAINER="Trainer"; ITEM="Item"; SUPPORTER="Supporter"

class Stage(Enum):
    BASIC="Basic"; STAGE1="Stage1"; STAGE2="Stage2"; EX="ex"

@dataclass
class Attack:
    name: str
    cost: List[str]
    damage: int
    effect: str = ""

@dataclass
class Card:
    card_id: str
    name: str
    card_type: CardType
    set_name: str
    pokemon_type: Optional[EnergyType] = None
    stage: Optional[Stage] = None
    hp: int = 0
    evolves_from: Optional[str] = None
    attacks: List[Attack] = field(default_factory=list)
    ability: Optional[str] = None
    retreat_cost: int = 1
    weakness: Optional[EnergyType] = None
    trainer_effect: Optional[str] = None

CARD_DB: Dict[str, Card] = {}
# evolves_from lookup: name -> list of card_ids that evolve from it
EVO_FROM: Dict[str, List[str]] = defaultdict(list)

ENERGY_MAP = {
    "Grass": EnergyType.GRASS, "Fire": EnergyType.FIRE,
    "Water": EnergyType.WATER, "Lightning": EnergyType.LIGHTNING,
    "Psychic": EnergyType.PSYCHIC, "Fighting": EnergyType.FIGHTING,
    "Darkness": EnergyType.DARKNESS, "Metal": EnergyType.METAL,
    "Dragon": EnergyType.DRAGON, "Colorless": EnergyType.COLORLESS,
    "Fairy": EnergyType.FAIRY,
}
STAGE_MAP = {
    "Basic": Stage.BASIC, "Stage1": Stage.STAGE1,
    "Stage2": Stage.STAGE2, "ex": Stage.EX,
}

def load_cards(path=CARDS_PATH):
    """Load cards.json, deduplicate by name (keep first occurrence = earliest set)."""
    global CARD_DB, EVO_FROM
    CARD_DB.clear(); EVO_FROM.clear()

    if not os.path.exists(path):
        print(f"WARNING: {path} not found. Run scraper.py first.")
        return

    with open(path) as f:
        raw = json.load(f)

    seen_cards = {}  # (name, hp, attack_count) -> card_id (first seen wins)
    skipped = 0

    for r in raw:
        name = r.get("name","").strip()
        if not name:
            continue

        # Deduplicate: same name + same HP + same number of attacks = alternate art only
        # Different HP or attacks = genuinely different card, keep both
        dedup_key = (name, r.get("hp", 0), len(r.get("attacks", [])))
        if dedup_key in seen_cards:
            skipped += 1
            continue

        ctype_str = r.get("card_type","Trainer")
        if ctype_str == "Pokemon":
            ctype = CardType.POKEMON
        elif ctype_str == "Supporter":
            ctype = CardType.SUPPORTER
        elif ctype_str == "Item":
            ctype = CardType.ITEM
        else:
            ctype = CardType.TRAINER

        pt = ENERGY_MAP.get(r.get("pokemon_type"), None)
        wk = ENERGY_MAP.get(r.get("weakness"), None)
        st = STAGE_MAP.get(r.get("stage"), Stage.BASIC) if ctype == CardType.POKEMON else None

        attacks = []
        for a in r.get("attacks", []):
            attacks.append(Attack(
                name=a.get("name",""),
                cost=a.get("cost", []),
                damage=a.get("damage", 0),
                effect=a.get("effect",""),
            ))

        cid = r["id"]
        card = Card(
            card_id=cid,
            name=name,
            card_type=ctype,
            set_name=r.get("set_name",""),
            pokemon_type=pt,
            stage=st,
            hp=r.get("hp",0),
            evolves_from=r.get("evolves_from"),
            attacks=attacks,
            ability=r.get("ability"),
            retreat_cost=r.get("retreat_cost",1),
            weakness=wk,
            trainer_effect=r.get("trainer_effect"),
        )
        CARD_DB[cid] = card
        seen_cards[dedup_key] = cid
        if card.evolves_from:
            EVO_FROM[card.evolves_from].append(cid)

    print(f"Loaded {len(CARD_DB)} unique cards ({skipped} alternate arts removed).")

def get_pokemon_cards():
    return [c for c in CARD_DB.values() if c.card_type == CardType.POKEMON]

def get_trainer_cards():
    return [c for c in CARD_DB.values() if c.card_type in (CardType.ITEM, CardType.SUPPORTER, CardType.TRAINER)]

def get_basics():
    return [c for c in get_pokemon_cards() if c.stage == Stage.BASIC]

# ─────────────────────────────────────────────────────────────
# AUTO-UPDATE: check Limitless for new cards
# ─────────────────────────────────────────────────────────────

SETS = [
    ("A1","Genetic Apex"),("A1a","Mythical Island"),("A2","Space-Time Smackdown"),
    ("A2a","Triumphant Light"),("A2b","Shining Revelry"),("A3","Celestial Guardians"),
    ("A3a","Extradimensional Crisis"),("A3b","Eevee Grove"),("A4","Wisdom of Sea and Sky"),
    ("A4a","Secluded Springs"),("A4b","Deluxe Pack: ex"),("B1","Mega Rising"),
    ("B1a","Crimson Blaze"),("B2","Fantastical Parade"),
]

def fetch_url(url, timeout=10):
    try:
        req = urllib.request.Request(url, headers={"User-Agent":"PTCGPocketAI/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="replace")
    except:
        return None

def check_for_new_cards(cards_path=CARDS_PATH):
    """Check Limitless for new sets or extra cards, return True if updated."""
    print("Checking Limitless TCG for new cards...")
    html = fetch_url("https://pocket.limitlesstcg.com/cards")
    if not html:
        print("  Could not reach Limitless TCG. Skipping update check.")
        return False

    # Find all set codes listed on the page
    found_sets = re.findall(r'/cards/([A-Z][A-Za-z0-9-]+)"', html)
    found_sets = list(dict.fromkeys(s for s in found_sets if re.match(r'^[A-Z][0-9]', s)))

    # Load existing cards
    existing = []
    if os.path.exists(cards_path):
        with open(cards_path) as f:
            existing = json.load(f)
    existing_ids = {c["id"] for c in existing}

    known_sets = {s[0] for s in SETS}
    new_sets = [s for s in found_sets if s not in known_sets]
    if new_sets:
        print(f"  NEW SETS DETECTED: {new_sets} — run scraper.py to add them!")

    # Check card counts for known sets
    updated = False
    for set_code, set_name in SETS:
        url = f"https://pocket.limitlesstcg.com/cards/{set_code}"
        shtml = fetch_url(url)
        if not shtml:
            continue
        nums = sorted(set(int(m) for m in re.findall(rf'/cards/{re.escape(set_code)}/(\d+)', shtml)))
        existing_set_ids = {c["id"] for c in existing if c.get("set_code")==set_code or c["id"].startswith(set_code+"-")}
        missing = [n for n in nums if f"{set_code}-{n:03d}" not in existing_ids]
        if missing:
            print(f"  {set_name}: {len(missing)} new cards found, fetching...")
            from scraper import parse_card_page
            for n in missing:
                url2 = f"https://pocket.limitlesstcg.com/cards/{set_code}/{n}"
                chtml = fetch_url(url2)
                card = parse_card_page(chtml, set_code, set_name, n) if chtml else None
                if card:
                    existing.append(card)
                    print(f"    Added: {card['name']}")
                time.sleep(0.3)
            updated = True
        else:
            print(f"  {set_name}: up to date ({len(existing_set_ids)} cards)")

    if updated:
        with open(cards_path, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"  cards.json updated!")
    else:
        print("  All sets up to date.")
    return updated

# ─────────────────────────────────────────────────────────────
# DECK VALIDATION — evolution chain legal check
# ─────────────────────────────────────────────────────────────

DECK_SIZE = 20
MAX_COPIES = 2
MIN_BASICS = 2

def validate_deck(deck):
    if len(deck) != DECK_SIZE:
        return False, f"size {len(deck)}"

    counts = Counter(deck)
    for cid, cnt in counts.items():
        if cnt > MAX_COPIES:
            return False, f"{cid} x{cnt}"
        if cid not in CARD_DB:
            return False, f"unknown {cid}"

    cards_in = [CARD_DB[cid] for cid in deck if cid in CARD_DB]

    # Count basics
    basics = sum(1 for c in cards_in if c.card_type == CardType.POKEMON and c.stage == Stage.BASIC)
    if basics < MIN_BASICS:
        return False, f"only {basics} basics"

    # Evolution chain check: every Stage1/Stage2/ex-evolution needs its pre-evo
    pokemon_names = {c.name for c in cards_in if c.card_type == CardType.POKEMON}
    for c in cards_in:
        if c.card_type == CardType.POKEMON and c.evolves_from:
            if c.evolves_from not in pokemon_names:
                return False, f"{c.name} needs {c.evolves_from}"

    return True, "OK"

def has_playable_attack(card):
    """Card must have at least one attack with ≤4 energy."""
    if card.card_type != CardType.POKEMON:
        return True
    if not card.attacks:
        return False
    return any(len(a.cost) <= 4 for a in card.attacks)

# ─────────────────────────────────────────────────────────────
# DECK BUILDING
# ─────────────────────────────────────────────────────────────

def build_legal_deck(ids):
    counts = Counter(ids)
    legal = []
    for cid, cnt in counts.items():
        if cid in CARD_DB:
            legal.extend([cid] * min(cnt, MAX_COPIES))
    if len(legal) > DECK_SIZE:
        legal = legal[:DECK_SIZE]
    basics = [c.card_id for c in get_basics() if has_playable_attack(c)]
    while len(legal) < DECK_SIZE and basics:
        legal.append(random.choice(basics))
    return legal

def random_deck():
    """Build a random but structurally legal deck with coherent energy type."""
    # Pick 1-2 energy types to focus on
    types = [c.pokemon_type for c in get_basics() if c.pokemon_type]
    focus = random.choice(types) if types else None
    same_type = [c for c in get_basics() if c.pokemon_type == focus and has_playable_attack(c)]
    any_basic = [c for c in get_basics() if has_playable_attack(c)]

    deck = []

    # 2-4 basics of focus type
    pool = same_type if same_type else any_basic
    for _ in range(random.randint(2, 4)):
        b = random.choice(pool)
        if deck.count(b.card_id) < MAX_COPIES:
            deck.append(b.card_id)
            # Add evolution line
            evos = [CARD_DB[cid] for cid in EVO_FROM.get(b.name, []) if cid in CARD_DB]
            for evo in evos:
                if len(deck) < DECK_SIZE - 2 and deck.count(evo.card_id) < MAX_COPIES:
                    deck.append(evo.card_id)
                    # Stage 2
                    evos2 = [CARD_DB[cid] for cid in EVO_FROM.get(evo.name, []) if cid in CARD_DB]
                    for evo2 in evos2:
                        if len(deck) < DECK_SIZE - 1 and deck.count(evo2.card_id) < MAX_COPIES:
                            deck.append(evo2.card_id)

    # Fill with trainers
    trainers = [c.card_id for c in get_trainer_cards()]
    while len(deck) < DECK_SIZE and trainers:
        t = random.choice(trainers)
        if deck.count(t) < MAX_COPIES:
            deck.append(t)

    return build_legal_deck(deck)

def deck_name(deck):
    cards = [CARD_DB[cid] for cid in deck if cid in CARD_DB]
    poke = [c for c in cards if c.card_type == CardType.POKEMON]
    stars = [p for p in poke if "ex" in p.name.lower() or p.stage == Stage.EX]
    if stars:
        return f"{max(stars, key=lambda p: p.hp).name} Deck"
    if poke:
        return f"{max(poke, key=lambda p: p.hp).name} Deck"
    return "Unknown Deck"

# ─────────────────────────────────────────────────────────────
# BATTLE ENGINE
# ─────────────────────────────────────────────────────────────

class StatusEffect(Enum):
    NONE="none"; POISONED="poisoned"; PARALYZED="paralyzed"
    ASLEEP="asleep"; BURNED="burned"; CONFUSED="confused"

class BattleResult(Enum):
    PLAYER1_WIN=1; PLAYER2_WIN=2; DRAW=0

@dataclass
class ActivePokemon:
    card: Card
    hp: int
    attached_energy: Dict = field(default_factory=dict)
    status: StatusEffect = StatusEffect.NONE
    turns_in_play: int = 0
    damage_counters: int = 0
    tool_attached: Optional[str] = None
    hp_bonus: int = 0

    @property
    def current_hp(self): return self.hp + self.hp_bonus - self.damage_counters
    @property
    def is_knocked_out(self): return self.current_hp <= 0
    def total_energy(self): return sum(self.attached_energy.values())

    def can_attack(self, attack):
        needed = {}
        for e in attack.cost: needed[e] = needed.get(e, 0) + 1
        colorless = needed.pop("Colorless", 0)
        for et, amt in needed.items():
            if self.attached_energy.get(et, 0) < amt: return False
        avail = sum(v for k, v in self.attached_energy.items()
                    if self.attached_energy.get(k, 0) > needed.get(k, 0) or k not in needed)
        return avail >= colorless

    def take_damage(self, dmg, attacker_type=None):
        if attacker_type and self.card.weakness == attacker_type: dmg += 20
        self.damage_counters += max(0, dmg)

    def add_energy(self, et, amt=1): self.attached_energy[et] = self.attached_energy.get(et, 0) + amt
    def remove_energy(self, et, amt=1): self.attached_energy[et] = max(0, self.attached_energy.get(et, 0) - amt)
    def heal(self, amt): self.damage_counters = max(0, self.damage_counters - amt)

@dataclass
class PlayerState:
    player_id: int
    deck: List[Card]
    hand: List[Card] = field(default_factory=list)
    active: Optional[ActivePokemon] = None
    bench: List[ActivePokemon] = field(default_factory=list)
    prize_cards_taken: int = 0
    prizes_needed: int = 2
    supporter_used: bool = False
    turn_count: int = 0
    energy_zone: Dict = field(default_factory=dict)
    main_energy_type: str = "Colorless"
    discard: List[Card] = field(default_factory=list)
    _giovanni_active: bool = False
    _retreat_reduction: int = 0

    def draw(self, n=1):
        drawn = []
        for _ in range(n):
            if self.deck: card = self.deck.pop(0); self.hand.append(card); drawn.append(card)
        return drawn

    def has_basic_in_hand(self): return any(c.card_type == CardType.POKEMON and c.stage == Stage.BASIC for c in self.hand)
    def get_basics_in_hand(self): return [c for c in self.hand if c.card_type == CardType.POKEMON and c.stage == Stage.BASIC]
    def get_evolutions_for(self, name): return [c for c in self.hand if c.card_type == CardType.POKEMON and c.evolves_from == name]
    def bench_has_space(self): return len(self.bench) < 3
    def all_pokemon(self):
        r = []
        if self.active: r.append(self.active)
        r.extend(self.bench)
        return r
    def generate_energy(self): self.energy_zone[self.main_energy_type] = self.energy_zone.get(self.main_energy_type, 0) + 1

class BattleEngine:
    MAX_TURNS = 60

    def build_player(self, pid, deck_ids):
        cards = [copy.deepcopy(CARD_DB[cid]) for cid in deck_ids if cid in CARD_DB]
        ec = {}
        for c in cards:
            if c.card_type == CardType.POKEMON and c.pokemon_type:
                ec[c.pokemon_type.value] = ec.get(c.pokemon_type.value, 0) + 1
        mt = max(ec, key=ec.get) if ec else "Colorless"
        random.shuffle(cards)
        return PlayerState(player_id=pid, deck=cards, main_energy_type=mt)

    def setup_game(self, p1, p2):
        for p in [p1, p2]:
            p.draw(5)
            if not p.has_basic_in_hand():
                p.deck.extend(p.hand); p.hand = []; random.shuffle(p.deck); p.draw(5)
            basics = p.get_basics_in_hand()
            if basics:
                s = basics[0]; p.hand.remove(s); p.active = ActivePokemon(card=s, hp=s.hp)
            else:
                db = [c for c in p.deck if c.card_type == CardType.POKEMON and c.stage == Stage.BASIC]
                if db: s = db[0]; p.deck.remove(s); p.active = ActivePokemon(card=s, hp=s.hp)

    def run_game(self, deck1, deck2):
        p1 = self.build_player(1, deck1); p2 = self.build_player(2, deck2)
        self.setup_game(p1, p2)
        cur, opp = p1, p2
        for turn in range(1, self.MAX_TURNS + 1):
            cur.turn_count += 1; cur.supporter_used = False; cur._giovanni_active = False
            # Check if can draw
            if not cur.deck:
                r = BattleResult.PLAYER2_WIN if cur.player_id == 1 else BattleResult.PLAYER1_WIN
                return r, turn, p1.prize_cards_taken, p2.prize_cards_taken
            cur.draw(1); cur.generate_energy()
            for pk in cur.all_pokemon(): pk.turns_in_play += 1
            self._ai_turn(cur, opp, is_first_turn=(turn == 1 and cur.player_id == 1))
            self._end_of_turn_status(cur)
            w = self._check_win(p1, p2)
            if w != BattleResult.DRAW:
                return w, turn, p1.prize_cards_taken, p2.prize_cards_taken
            cur, opp = opp, cur
        if p1.prize_cards_taken > p2.prize_cards_taken: w = BattleResult.PLAYER1_WIN
        elif p2.prize_cards_taken > p1.prize_cards_taken: w = BattleResult.PLAYER2_WIN
        else: w = BattleResult.DRAW
        return w, self.MAX_TURNS, p1.prize_cards_taken, p2.prize_cards_taken

    def _ai_turn(self, player, opponent, is_first_turn):
        self._bench_basics(player)
        self._evolve(player)
        self._play_trainers(player, opponent)
        self._attach_energy(player)
        self._use_abilities(player, opponent)
        if not is_first_turn and player.active and not player.active.is_knocked_out:
            self._attack(player, opponent)
        self._handle_kos(player, opponent)

    def _bench_basics(self, p):
        for c in list(p.hand):
            if not p.bench_has_space(): break
            if c.card_type == CardType.POKEMON and c.stage == Stage.BASIC:
                p.hand.remove(c); p.bench.append(ActivePokemon(card=c, hp=c.hp))

    def _evolve(self, p):
        for pk in p.all_pokemon():
            if pk.turns_in_play < 2: continue
            evos = p.get_evolutions_for(pk.card.name)
            if evos:
                ev = evos[0]; p.hand.remove(ev)
                pk.card = ev; pk.hp = ev.hp; pk.hp_bonus = 0

    def _play_trainers(self, p, opp):
        for c in list(p.hand):
            if c.card_type not in (CardType.ITEM, CardType.SUPPORTER, CardType.TRAINER): continue
            if c.card_type == CardType.SUPPORTER:
                if p.supporter_used: continue
                # Gengar ex locks supporters
                if any("Shadowy Spellbind" in (pk.card.ability or "") for pk in opp.all_pokemon()): continue
                self._apply_supporter(c, p, opp)
                if c in p.hand:
                    p.hand.remove(c); p.discard.append(c)
                p.supporter_used = True
            elif c.card_type == CardType.ITEM:
                if self._should_item(c, p, opp):
                    self._apply_item(c, p, opp)
                    if c in p.hand:
                        p.hand.remove(c); p.discard.append(c)

    def _should_item(self, c, p, opp):
        e = c.trainer_effect or ""
        if "heal" in e.lower(): return p.active and p.active.damage_counters >= 20
        if "hp_boost" in e or "toughness" in e.lower(): return p.active and p.active.hp_bonus == 0
        if "retaliation" in e or "helmet" in e.lower(): return p.active and p.active.tool_attached is None
        return True

    def _apply_supporter(self, c, p, opp):
        e = (c.trainer_effect or "").lower()
        cn = c.name.lower()
        
        # Professor's Research - discard hand, draw 2
        if "professor" in cn:
            p.deck.extend(p.hand); p.hand = []
            random.shuffle(p.deck); p.draw(2)
        # Cynthia - draw 3
        elif "cynthia" in cn:
            p.draw(3)
        # Giovanni - damage boost
        elif "giovanni" in cn:
            p._giovanni_active = True
        # Misty - flip coin, heal 50 or Water
        elif "misty" in cn:
            if p.active:
                if random.random() < 0.5:
                    p.active.heal(50)
                elif p.active.card.pokemon_type and p.active.card.pokemon_type.value == "Water":
                    p.active.add_energy("Water", 1)
        # Erika - heal 30
        elif "erika" in cn:
            if p.active: p.active.heal(30)
        # Brock - damage to opponent bench
        elif "brock" in cn:
            if opp.bench: random.choice(opp.bench).take_damage(20)
        # Sabrina - switch opponent
        elif "sabrina" in cn:
            if opp.bench:
                if opp.active: opp.bench.append(opp.active)
                opp.active = opp.bench.pop(0)
        # Cyrus - damage to opponent bench
        elif "cyrus" in cn:
            if opp.bench: random.choice(opp.bench).take_damage(30)
        # Lt. Surge - Electric attachment
        elif "surge" in cn:
            p.energy_zone["Lightning"] = p.energy_zone.get("Lightning", 0) + 1
        # Blaine - Fire attachment
        elif "blaine" in cn:
            p.energy_zone["Fire"] = p.energy_zone.get("Fire", 0) + 1
        # Koga - Psychic attachment  
        elif "koga" in cn:
            p.energy_zone["Psychic"] = p.energy_zone.get("Psychic", 0) + 1
        # Falkner - Colorless attachment
        elif "falkner" in cn:
            p.energy_zone["Colorless"] = p.energy_zone.get("Colorless", 0) + 1
        # Bugsy - Fighting attachment
        elif "bugsy" in cn:
            p.energy_zone["Fighting"] = p.energy_zone.get("Fighting", 0) + 1
        # Whitney - draw 2
        elif "whitney" in cn:
            p.draw(2)
        # Morty - heal 50
        elif "morty" in cn:
            if p.active: p.active.heal(50)
        # Janine - poison opponent
        elif "janine" in cn:
            if opp.active: opp.active.status = StatusEffect.POISONED
        # Chuck - damage to opponent
        elif "chuck" in cn:
            if opp.active: opp.active.take_damage(30)
        # Brendan - draw 2
        elif "brendan" in cn:
            p.draw(2)
        # May - draw 2
        elif "may" in cn:
            p.draw(2)
        # Wally - search and attach
        elif "wally" in cn:
            basics = [c2 for c2 in p.deck if c2.card_type == CardType.POKEMON and c2.stage == Stage.BASIC]
            if basics:
                f = random.choice(basics); p.deck.remove(f); p.hand.append(f)
        # Guzma - switch your active
        elif "guzma" in cn:
            if p.bench:
                if p.active: p.bench.append(p.active)
                p.active = p.bench.pop(0)
        # Acerola - heal 60
        elif "acerola" in cn:
            if p.active: p.active.heal(60)
        # Lillie - draw 1
        elif "lillie" in cn:
            p.draw(1)
        # Hau - draw 2
        elif "hau" in cn:
            p.draw(2)
        # Plumeria - add dark energy
        elif "plumeria" in cn:
            p.energy_zone["Darkness"] = p.energy_zone.get("Darkness", 0) + 1
        # Olivia - draw 1
        elif "olivia" in cn:
            p.draw(1)
        # Default draw for other supporters
        elif "draw" in e:
            p.draw(2)
        # Damage boost
        elif "damage" in e and "boost" in e:
            p._giovanni_active = True
        # Water flip
        elif "water" in e and "flip" in e:
            coins = sum(1 for _ in range(3) if random.random() < 0.5)
            if p.active and p.active.card.pokemon_type and p.active.card.pokemon_type.value == "Water":
                p.active.add_energy("Water", coins)
        # Switch
        elif "switch" in e or "swap" in e:
            if opp.bench:
                na = random.choice(opp.bench); opp.bench.remove(na)
                if opp.active: opp.bench.append(opp.active)
                opp.active = na
        # Search
        elif "search" in e or "find" in e:
            typ = None
            for t in ["Fighting","Grass","Fire","Water","Lightning","Psychic","Darkness","Metal"]:
                if t.lower() in e: typ = t; break
            candidates = [c2 for c2 in p.deck if c2.card_type == CardType.POKEMON and c2.stage == Stage.BASIC and (typ is None or (c2.pokemon_type and c2.pokemon_type.value == typ))]
            for b in candidates[:2]: p.deck.remove(b); p.hand.append(b)
        # Heal
        elif "heal" in e:
            for pk in p.all_pokemon():
                if pk.card.pokemon_type and pk.card.pokemon_type.value in e:
                    pk.heal(50)
        # Bench damage
        elif "bench" in e and "damage" in e:
            if opp.bench: random.choice(opp.bench).take_damage(30)
        # Energy move
        elif "energy" in e and "move" in e:
            if p.bench and p.active:
                bp = max(p.bench, key=lambda pk: pk.total_energy())
                for et, amt in list(bp.attached_energy.items()):
                    if amt > 0: bp.remove_energy(et, 1); p.active.add_energy(et, 1); break

    def _apply_item(self, c, p, opp):
        e = (c.trainer_effect or "").lower()
        cn = c.name.lower()
        
        # Potion - heal 30 to one Pokémon
        if "potion" in cn or "heal" in e and "30" in e:
            if p.active: p.active.heal(30)
            elif p.bench: p.bench[0].heal(30)
        # X Speed - switch active with bench
        elif "x speed" in cn or ("switch" in e and "free" in e):
            if p.bench:
                if p.active: p.bench.append(p.active)
                p.active = p.bench.pop(0)
        # Energy Retrieval - get 2 basic energy
        elif "energy retrieval" in cn:
            # In PTCG Pocket, energy is handled via energy_zone
            p.energy_zone[p.main_energy_type] = p.energy_zone.get(p.main_energy_type, 0) + 2
        # Pokémon Center Lady - heal 80
        elif "pokemon center" in cn:
            if p.active: p.active.heal(80)
        # Flipper - switch opponent's active
        elif "flipper" in cn or ("opponent" in e and "switch" in e):
            if opp.bench:
                if opp.active: opp.bench.append(opp.active)
                opp.active = opp.bench.pop(0)
        # Boss's Orders - switch opponent's active to specific
        elif "boss" in cn or ("orders" in cn and "switch" in e):
            if opp.bench:
                if opp.active: opp.bench.append(opp.active)
                opp.active = opp.bench.pop(0)
        # Marnie - shuffle opponent's hand, draw 4
        elif "marnie" in cn:
            opp.deck.extend(opp.hand); opp.hand = []
            random.shuffle(opp.deck); opp.draw(4)
        # Professor's Research - discard hand, draw 2
        elif "professor" in cn:
            p.deck.extend(p.hand); p.hand = []
            random.shuffle(p.deck); p.draw(2)
        # Quick Ball - search basic, draw 1
        elif "quick" in cn:
            basics = [c2 for c2 in p.deck if c2.card_type == CardType.POKEMON and c2.stage == Stage.BASIC]
            if basics:
                f = random.choice(basics); p.deck.remove(f); p.hand.append(f); p.draw(1)
        # Ultra Ball - discard 2, search Pokémon
        elif "ultra" in cn:
            if len(p.hand) >= 2:
                discards = [c for c in p.hand if c.card_type == CardType.POKEMON][:2]
                for d in discards: p.hand.remove(d); p.discard.append(d)
            basics = [c2 for c2 in p.deck if c2.card_type == CardType.POKEMON and c2.stage == Stage.BASIC]
            if basics:
                f = random.choice(basics); p.deck.remove(f); p.hand.append(f)
        # Great Ball - search Pokémon
        elif "great ball" in cn:
            basics = [c2 for c2 in p.deck if c2.card_type == CardType.POKEMON]
            if basics:
                f = random.choice(basics); p.deck.remove(f); p.hand.append(f)
        # Pokéball - search basic
        elif "pokeball" in cn:
            basics = [c2 for c2 in p.deck if c2.card_type == CardType.POKEMON and c2.stage == Stage.BASIC]
            if basics:
                f = random.choice(basics); p.deck.remove(f); p.hand.append(f)
        # Rare Candy - evolve immediately
        elif "rare candy" in cn:
            for pk in list(p.bench):
                evos = p.get_evolutions_for(pk.card.name)
                if evos and pk.turns_in_play >= 1:
                    ev = evos[0]
                    if ev in p.hand:
                        p.hand.remove(ev)
                        pk.card = ev; pk.hp = ev.hp; pk.hp_bonus = 0
                        break
        # Evolution incense / Eviolite - more evolutions
        elif "evolve" in e and "incense" in cn:
            pass  # Already handled by evolution logic
        # Retreat cost reduction
        elif "retreat" in e:
            p._retreat_reduction = getattr(p, '_retreat_reduction', 0) + 2
        # Search basics
        elif "search" in e or "find" in e:
            basics = [c2 for c2 in p.deck if c2.card_type == CardType.POKEMON and c2.stage == Stage.BASIC]
            if basics: f = random.choice(basics); p.deck.remove(f); p.hand.append(f)
        # HP boost
        elif "hp" in e or "toughness" in e:
            if p.active: p.active.hp_bonus += 50
        # Rocky Helmet / protective
        elif "helmet" in e or "retaliation" in e:
            if p.active: p.active.tool_attached = "Rocky Helmet"
        # Red Card - shuffle opponent hand
        elif "red card" in cn:
            opp.deck.extend(opp.hand); opp.hand = []
            random.shuffle(opp.deck); opp.draw(3)
        # Counter - next attack does more
        elif "counter" in cn:
            if p.active: p.active._counter_boost = True
        # X Attack - boost attack
        elif "x attack" in cn:
            if p.active: p.active._attack_boost = 20
        # X Defend - boost defense  
        elif "x defend" in cn:
            if p.active: p.active._defense_boost = 20
        # Misty - flip coin, heads heal 50
        elif "misty" in cn:
            if p.active and random.random() < 0.5: p.active.heal(50)
        # Erika - heal 30
        elif "erika" in cn:
            if p.active: p.active.heal(30)
        # Brock - damage to opponent bench
        elif "brock" in cn:
            if opp.bench: random.choice(opp.bench).take_damage(20)
        # Giovanni - boost damage
        elif "giovanni" in cn:
            p._giovanni_active = True
        # Sabrina - switch opponent
        elif "sabrina" in cn:
            if opp.bench:
                if opp.active: opp.bench.append(opp.active)
                opp.active = opp.bench.pop(0)
        # Default heal
        elif "heal" in e:
            if p.active: p.active.heal(20)
        
        # X Accuracy - ignore resistance
        elif "accuracy" in cn:
            if p.active: p.active._ignore_resistance = True
        
        # Definite HP boost
        elif "full heal" in cn or "fully heal" in cn:
            if p.active: p.active.heal(p.active.card.hp)
        
        # Energy search
        elif "energy search" in cn:
            p.energy_zone[p.main_energy_zone] = p.energy_zone.get(p.main_energy_zone, 0) + 1
        
        # Pokemon Trader
        elif "trader" in cn:
            # Swap Pokemon in hand with deck
            pass
        
        # Escape Board
        elif "escape" in cn:
            pass  # Used outside battle

    def _attach_energy(self, p):
        for et, amt in list(p.energy_zone.items()):
            if amt <= 0: continue
            target = self._best_energy_target(p, et)
            if target:
                target.add_energy(et, 1); p.energy_zone[et] -= 1
                if p.energy_zone[et] <= 0: del p.energy_zone[et]

    def _best_energy_target(self, p, et):
        best_s, best_pk = -1, p.active
        for pk in p.all_pokemon():
            if not pk.card.attacks: continue
            for atk in pk.card.attacks:
                needed = len(atk.cost); curr = pk.total_energy()
                remaining = max(0, needed - curr - 1)
                s = (atk.damage / (remaining + 1)) * (1.5 if pk == p.active else 1.0)
                if s > best_s: best_s = s; best_pk = pk
        return best_pk

    def _use_abilities(self, p, opp):
        for pk in p.all_pokemon():
            ab = pk.card.ability
            if not ab: continue
            ab_lower = ab.lower()
            
            # Extra energy abilities (Solgaleo, etc)
            if "extra_energy" in ab_lower or "inferno dance" in ab_lower or "psy shadow" in ab_lower:
                p.energy_zone[p.main_energy_type] = p.energy_zone.get(p.main_energy_type, 0) + 1
            
            # Bench heal abilities
            elif "heal" in ab_lower and "bench" in ab_lower:
                for bp in p.bench: bp.heal(10)
            
            # Energy movement (Wash Out)
            elif "wash out" in ab_lower or "move_energy" in ab_lower:
                if p.bench and p.active:
                    bp = max(p.bench, key=lambda x: x.total_energy())
                    for et, amt in list(bp.attached_energy.items()):
                        if amt > 0: bp.remove_energy(et, 1); p.active.add_energy(et, 1); break
            
            # Spirit abilities (no retreat cost)
            elif "no retreat" in ab_lower or "spirit" in ab_lower:
                p._retreat_reduction = 99
            
            # Quick draw (draw card)
            elif "quick draw" in ab_lower or "draw" in ab_lower and "attack" not in ab_lower:
                p.draw(1)
            
            # Protective abilities
            elif "protect" in ab_lower or "shield" in ab_lower:
                pass  # Could add damage reduction
            
            # Poach abilities (damage to benched)
            elif "poach" in ab_lower:
                if opp.bench: random.choice(opp.bench).take_damage(20)
            
            # Intimidate-like (opp damage reduction)
            elif "intimidate" in ab_lower:
                pass  # Simplified
            
            # Reach (attack benched)
            elif "reach" in ab_lower:
                pass  # Already can attack benched with snipe
            
            # Fury Strike
            elif "fury" in ab_lower:
                pass  # Already handled by multi-hit
            
            # Undermine
            elif "undermine" in ab_lower:
                if opp.active and opp.active.status != StatusEffect.NONE:
                    opp.active.take_damage(30)
            
            # Vengeance
            elif "vengeance" in ab_lower or "revenge" in ab_lower:
                pass  # Would need tracking
            
            # Scorching
            elif "scorch" in ab_lower:
                pass  # Fire synergy
            
            # Roaring Moon / Ancient powers
            elif "ancient" in ab_lower or "roaring" in ab_lower:
                p.draw(1)
            
            # Radiant Pokémon abilities
            elif "radiant" in ab_lower:
                pass  # Special mechanics
            
            # Delta (different types)
            elif "delta" in ab_lower:
                pass  # Type change
            
            # Pokemon with star (ACE SPEC)
            elif "ace spec" in ab_lower:
                pass  # One per deck
            
            # Restored Pokemon
            elif "restored" in ab_lower:
                pass  # Special mechanics
            
            # VMAX abilities
            elif "vmax" in ab_lower:
                pass  # Big Pokemon
            
            # VSTAR abilities
            elif "vstar" in ab_lower:
                p.draw(2)  # VSTAR power usually draws
            
            # Mega abilities
            elif "mega" in ab_lower:
                pass  # Mega evolution
            
            # Prism abilities
            elif "prism" in ab_lower:
                p.energy_zone[p.main_energy_type] = p.energy_zone.get(p.main_energy_type, 0) + 1
            
            # Ultra Beast
            elif "ultra beast" in ab_lower:
                pass
            
            # TAG TEAM
            elif "tag team" in ab_lower:
                p.draw(1)
            
            # Pokémon-GX (like ex)
            elif "-gx" in pk.card.name.lower():
                pass  # Already handled as ex

    def _attack(self, p, opp):
        if not p.active or not opp.active: return
        a = p.active
        if a.status == StatusEffect.PARALYZED: a.status = StatusEffect.NONE; return
        if a.status == StatusEffect.ASLEEP:
            if random.random() < 0.5: a.status = StatusEffect.NONE
            else: return
        if a.status == StatusEffect.CONFUSED:
            if random.random() < 0.5:
                a.take_damage(30)  # Confusion self-hit
                return
        # Apply status damage first
        if a.status == StatusEffect.BURNED:
            a.take_damage(20)
        if a.status == StatusEffect.POISONED:
            a.take_damage(10)
        best_atk, best_dmg = None, -1
        for atk in a.card.attacks:
            if a.can_attack(atk):
                dmg = self._calc_dmg(atk, a, opp.active, p)
                # Apply attack boosts
                dmg += getattr(a, '_attack_boost', 0)
                # Counter recognition
                if hasattr(a, '_counter_boost'):
                    dmg += 30
                    a._counter_boost = False
                if dmg > best_dmg: best_dmg = dmg; best_atk = atk
        if best_atk: self._exec_attack(best_atk, a, p, opp)

    def _calc_dmg(self, atk, attacker, defender, p):
        dmg = atk.damage
        
        # Weakness
        if defender.card.weakness and attacker.card.pokemon_type and defender.card.weakness == attacker.card.pokemon_type:
            dmg += 20
        
        # Giovanni boost
        if p._giovanni_active: dmg += 10
        
        # Resistance (simplified - some cards have resistance)
        # Most PTCG Pocket cards don't have resistance implemented
        
        e = atk.effect.lower() if atk.effect else ""
        
        # Bench damage times
        if "bench" in e and "times" in e: dmg = 30 * len(p.bench)
        # Flip 4 coins
        elif "flip" in e and "4" in e: dmg += 50 * sum(1 for _ in range(4) if random.random() < 0.5)
        # Flip coin
        elif "flip" in e and "coin" in e: dmg += atk.damage // 2 if random.random() < 0.5 else 0
        # Metal energy boost
        elif "metal" in e and "energy" in e: dmg += attacker.attached_energy.get("Metal", 0) * 20
        # Dark energy boost
        elif "darkness" in e and "energy" in e: dmg += attacker.attached_energy.get("Darkness", 0) * 20
        # Fire energy boost
        elif "fire" in e and "energy" in e: dmg += attacker.attached_energy.get("Fire", 0) * 20
        # Water energy boost
        elif "water" in e and "energy" in e: dmg += attacker.attached_energy.get("Water", 0) * 20
        # Lightning energy boost
        elif "lightning" in e and "energy" in e: dmg += attacker.attached_energy.get("Lightning", 0) * 20
        # Psychic energy boost
        elif "psychic" in e and "energy" in e: dmg += attacker.attached_energy.get("Psychic", 0) * 20
        # Grass energy boost
        elif "grass" in e and "energy" in e: dmg += attacker.attached_energy.get("Grass", 0) * 20
        # Fighting energy boost
        elif "fighting" in e and "energy" in e: dmg += attacker.attached_energy.get("Fighting", 0) * 20
        # Number of energies
        elif "energy" in e and ("attach" in e or "total" in e):
            dmg += attacker.total_energy() * 10
        # More coins = more damage
        elif "coin" in e:
            import re
            nums = re.findall(r'\d+', e)
            if nums:
                n = int(nums[0])
                dmg += (atk.damage // 2) * sum(1 for _ in range(n) if random.random() < 0.5)
        # HP threshold
        elif "hp" in e and ("below" in e or "less" in e):
            if defender.current_hp <= 60: dmg *= 2
        # Confusion damage
        if hasattr(attacker, 'status') and attacker.status == StatusEffect.CONFUSED:
            if random.random() < 0.5:
                return 0  # Confusion self-hit
        
        # Heal attacker
        elif "heal" in e:
            attacker.heal(min(30, attacker.card.hp - attacker.current_hp))
        
        # Self-damage (like Explosion)
        elif "self" in e and "damage" in e:
            dmg = attacker.card.hp
        
        # Damage based on your bench count
        elif "your bench" in e or "your pokemon" in e:
            dmg = 30 * len(p.bench)
        
        # Damage based on opponent's benched
        elif "opponent bench" in e:
            dmg = 20 * len(defender.owner.bench) if hasattr(defender, 'owner') else 0
        
        # Damage equal to energy attached
        elif "energy attached" in e:
            dmg = attacker.total_energy() * 20
        
        # Prevent opponent attack
        elif "prevent" in e and "attack" in e:
            pass  # Already handled by not attacking
        
        # Retreat assistance
        elif "retreat" in e and "cost" in e:
            pass  # Simplified
        
        return max(0, dmg)

    def _exec_attack(self, atk, attacker, p, opp):
        defender = opp.active
        dmg = self._calc_dmg(atk, attacker, defender, p)
        defender.take_damage(dmg, attacker_type=attacker.card.pokemon_type)
        e = atk.effect.lower() if atk.effect else ""
        if "discard" in e and "all" in e: attacker.attached_energy.clear()
        elif "discard" in e:
            rem = 2
            for et in list(attacker.attached_energy.keys()):
                if rem <= 0: break
                r = min(rem, attacker.attached_energy[et]); attacker.remove_energy(et, r); rem -= r
        if "bench" in e and "damage" in e and "times" not in e:
            for bp in opp.bench: bp.take_damage(30)
        elif "snipe" in e or "bench" in e and "20" in e:
            if opp.bench: random.choice(opp.bench).take_damage(20)
        if "paralyze" in e and random.random() < 0.3:
            defender.status = StatusEffect.PARALYZED
        if "poison" in e: defender.status = StatusEffect.POISONED
        if "sleep" in e or "asleep" in e:
            if random.random() < 0.3: defender.status = StatusEffect.ASLEEP
        if "confuse" in e or "confused" in e:
            if random.random() < 0.3: defender.status = StatusEffect.CONFUSED
        if "burn" in e and random.random() < 0.3:
            defender.status = StatusEffect.BURNED
        if defender.tool_attached == "Rocky Helmet" and dmg > 0:
            attacker.take_damage(20)
        p._giovanni_active = False

    def _end_of_turn_status(self, p):
        if p.active:
            if p.active.status == StatusEffect.POISONED: p.active.take_damage(10)
            elif p.active.status == StatusEffect.BURNED: p.active.take_damage(20)
            elif p.active.status == StatusEffect.ASLEEP:
                if random.random() < 0.5: p.active.status = StatusEffect.NONE
    
    def _can_retreat(self, p):
        if not p.active: return True
        retreat_cost = p.active.card.retreat_cost
        if retreat_cost is None: retreat_cost = 0
        reduction = getattr(p, '_retreat_reduction', 0)
        actual_cost = max(0, retreat_cost - reduction)
        energy_needed = actual_cost
        for et, amt in p.active.attached_energy.items():
            energy_needed -= amt
        return energy_needed <= 0
    
    def _do_retreat(self, p):
        if not p.bench: return False
        if self._can_retreat(p):
            # Discard energy
            p.active.attached_energy.clear()
            # Switch
            if p.active: p.bench.append(p.active)
            p.active = p.bench.pop(0)
            return True
        return False

    def _handle_kos(self, atk_p, def_p):
        if def_p.active and def_p.active.is_knocked_out:
            is_ex = "ex" in def_p.active.card.name.lower() or def_p.active.card.stage == Stage.EX
            atk_p.prize_cards_taken += 2 if is_ex else 1
            def_p.active = None
            if def_p.bench:
                na = max(def_p.bench, key=lambda pk: pk.current_hp)
                def_p.bench.remove(na); def_p.active = na
        for bp in list(def_p.bench):
            if bp.is_knocked_out:
                is_ex = "ex" in bp.card.name.lower() or bp.card.stage == Stage.EX
                atk_p.prize_cards_taken += 2 if is_ex else 1
                def_p.bench.remove(bp)
        if atk_p.active and atk_p.active.is_knocked_out:
            def_p.prize_cards_taken += 1; atk_p.active = None
            if atk_p.bench:
                na = max(atk_p.bench, key=lambda pk: pk.current_hp)
                atk_p.bench.remove(na); atk_p.active = na

    def _check_win(self, p1, p2):
        if p1.prize_cards_taken >= p1.prizes_needed: return BattleResult.PLAYER1_WIN
        if p2.prize_cards_taken >= p2.prizes_needed: return BattleResult.PLAYER2_WIN
        if not p1.active and not p1.bench: return BattleResult.PLAYER2_WIN
        if not p2.active and not p2.bench: return BattleResult.PLAYER1_WIN
        return BattleResult.DRAW

# ─────────────────────────────────────────────────────────────
# GENETIC ALGORITHM
# ─────────────────────────────────────────────────────────────

def simulate_match(d1, d2, games=None):
    if games is None: games = CTRL.games_per_eval
    eng = BattleEngine(); wins = 0
    for _ in range(games):
        r, _, _, _ = eng.run_game(copy.deepcopy(d1), copy.deepcopy(d2))
        if r == BattleResult.PLAYER1_WIN: wins += 1
        elif r == BattleResult.DRAW: wins += 0.5
    return wins / games

def evaluate_deck(deck, pool, my_fitness=0.5):
    if not pool: return 0.5
    # Match against opponents with similar fitness (±15% range) for fair evaluation
    fitness_tolerance = 0.15
    similar = [o for o in pool if abs(hash(str(o)) % 100 - (my_fitness * 100)) < (fitness_tolerance * 100)]
    if len(similar) < 3:
        similar = pool  # fallback if not enough similar
    opps = random.sample(similar, min(CTRL.tournament_size, len(similar)))
    return sum(simulate_match(deck, o) for o in opps) / len(opps)

def crossover(p1, p2):
    split = random.randint(5, DECK_SIZE - 5)
    child = p1[:split] + p2[split:]
    counts = Counter(child); fixed = []
    for cid in child:
        if counts[cid] > MAX_COPIES:
            counts[cid] -= 1
            reps = [c for c in (p1 + p2) if counts.get(c, 0) < MAX_COPIES and c in CARD_DB]
            if reps: nc = random.choice(reps); fixed.append(nc); counts[nc] = counts.get(nc, 0) + 1
        else: fixed.append(cid)
    return build_legal_deck(fixed)

def mutate(deck):
    rate = CTRL.mutation_rate
    deck = deck.copy(); all_ids = list(CARD_DB.keys())
    for i in range(len(deck)):
        if random.random() < rate:
            nc = random.choice(all_ids)
            test = deck.copy(); test[i] = nc
            if Counter(test)[nc] <= MAX_COPIES: deck[i] = nc
    return build_legal_deck(deck)

# ─────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────

def init_db(path):
    conn = sqlite3.connect(path); c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS generations(
        id INTEGER PRIMARY KEY, generation INTEGER, timestamp TEXT,
        best_deck TEXT, best_fitness REAL, avg_fitness REAL, deck_name TEXT,
        pop_size INTEGER, games_per_eval INTEGER, mutation_rate REAL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS decks(
        id INTEGER PRIMARY KEY, generation INTEGER, deck_ids TEXT,
        fitness REAL, deck_name TEXT, is_elite INTEGER DEFAULT 0)""")
    c.execute("""CREATE TABLE IF NOT EXISTS deck_memory(
        deck_hash TEXT PRIMARY KEY, deck_ids TEXT, fitness REAL,
        deck_name TEXT, times_tested INTEGER DEFAULT 1,
        last_gen INTEGER, first_seen INTEGER)""")
    c.execute("""CREATE TABLE IF NOT EXISTS matchup_memory(
        deck_a_name TEXT, deck_b_name TEXT,
        wins_a INTEGER DEFAULT 0, total INTEGER DEFAULT 0,
        PRIMARY KEY(deck_a_name, deck_b_name))""")
    conn.commit(); conn.close()

def save_gen(path, gen, pop, ctrl_snap):
    pop_s = sorted(pop, key=lambda d: d['fitness'], reverse=True)
    best = pop_s[0]; avg = sum(d['fitness'] for d in pop) / len(pop)
    conn = sqlite3.connect(path); c = conn.cursor()
    c.execute("INSERT INTO generations(generation,timestamp,best_deck,best_fitness,avg_fitness,deck_name,pop_size,games_per_eval,mutation_rate) VALUES(?,?,?,?,?,?,?,?,?)",
        (gen, time.strftime('%Y-%m-%dT%H:%M:%S'), json.dumps(best['deck']),
         best['fitness'], avg, best['name'],
         ctrl_snap['population_size'], ctrl_snap['games_per_eval'], ctrl_snap['mutation_rate']))
    for d in pop:
        c.execute("INSERT INTO decks(generation,deck_ids,fitness,deck_name,is_elite) VALUES(?,?,?,?,?)",
            (gen, json.dumps(d['deck']), d['fitness'], d['name'], d.get('is_elite', 0)))
    conn.commit(); conn.close()
    return best, avg

# ─────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────

def deck_hash(deck):
    return ",".join(sorted(deck))

def load_memory(db):
    if not os.path.exists(db): return {}
    conn = sqlite3.connect(db); c = conn.cursor()
    try:
        c.execute("SELECT deck_hash, fitness FROM deck_memory")
        mem = {row[0]: row[1] for row in c.fetchall()}
    except: mem = {}
    conn.close(); return mem

def save_to_memory(db, deck, fitness, name, gen):
    h = deck_hash(deck)
    conn = sqlite3.connect(db); c = conn.cursor()
    try:
        c.execute("""INSERT INTO deck_memory(deck_hash,deck_ids,fitness,deck_name,times_tested,last_gen,first_seen)
                     VALUES(?,?,?,?,1,?,?) ON CONFLICT(deck_hash) DO UPDATE SET
                     fitness=MAX(fitness,excluded.fitness),times_tested=times_tested+1,last_gen=excluded.last_gen""",
                  (h, json.dumps(deck), fitness, name, gen, gen))
        conn.commit()
    except: pass
    conn.close()

def get_best_matchup(db, deck_name):
    conn = sqlite3.connect(db); c = conn.cursor()
    try:
        c.execute("""SELECT deck_b_name, CAST(wins_a AS REAL)/total as wr, total
                     FROM matchup_memory WHERE deck_a_name=? AND total>=5
                     ORDER BY wr DESC LIMIT 3""", (deck_name,))
        rows = c.fetchall()
    except: rows = []
    conn.close(); return rows

def get_worst_matchup(db, deck_name):
    conn = sqlite3.connect(db); c = conn.cursor()
    try:
        c.execute("""SELECT deck_b_name, CAST(wins_a AS REAL)/total as wr, total
                     FROM matchup_memory WHERE deck_a_name=? AND total>=5
                     ORDER BY wr ASC LIMIT 3""", (deck_name,))
        rows = c.fetchall()
    except: rows = []
    conn.close(); return rows

META_SEEDS = {
    # Current S-Tier meta (from tournament results)
    "Giratina ex Darkrai ex": ["Giratina ex","Darkrai ex","Yveltal","Giovanni","Cynthia","Professor's Research","Pokeball","Cape of Toughness"],
    "Giratina ex Greninja": ["Giratina ex","Greninja","Gyarados ex","Staryu","Misty","Professor's Research","Pokeball"],
    "Garchomp ex": ["Garchomp ex","Gabite","Gible","Diancie","Cynthia","Professor's Research","Pokeball"],
    "Arceus ex Crobat": ["Arceus ex","Crobat ex","Golbat","Zubat","Giovanni","Professor's Research","Pokeball"],
    "Charizard ex": ["Charizard ex","Charmeleon","Charmander","Moltres ex","Giovanni","Professor's Research","Pokeball"],
    # High tier
    "Solgaleo ex Skarmory": ["Solgaleo ex","Cosmog","Solgaleo","Skarmory","Skull Fossil","Cynthia","Professor's Research"],
    "Decidueye ex": ["Decidueye ex","Dartrix","Rowlet","Giovanni","Professor's Research","Pokeball","Acerola"],
    "Magnezone": ["Magnezone","Magneton","Magnemite","Giovanni","Professor's Research","Pokeball","Energy Retrieval"],
    "Lycanroc": ["Lycanroc","Rockruff","Giovanni","Professor's Research","Pokeball","Cape of Toughness"],
    "Rampardos": ["Rampardos","Cranidos","Skull Fossil","Riolu","Lucario","Cyrus","Professor's Research","Pokeball"],
    "Lucario ex": ["Lucario ex","Riolu","Machamp ex","Machoke","Machop","Brock","Professor's Research"],
    # Mid tier
    "Mewtwo ex": ["Mewtwo ex","Gardevoir","Kirlia","Ralts","Sabrina","Professor's Research","Pokeball"],
    "Gengar ex": ["Gengar ex","Haunter","Gastly","Mewtwo ex","Sabrina","Professor's Research","Pokeball"],
    "Palkia ex": ["Palkia ex","Origin Forme Palkia","Palkia","Dawn","Cynthia","Professor's Research","Pokeball"],
    "Ho-Oh ex": ["Ho-Oh ex","Moltres ex","Fire Energy","Giovanni","Professor's Research","Pokeball","Cape of Toughness"],
    "Entei ex": ["Entei ex","Arcanine ex","Growlithe","Giovanni","Professor's Research","Pokeball"],
    "Blastoise ex": ["Blastoise ex","Wartortle","Squirtle","Misty","Professor's Research","Pokeball","Water Energy"],
    "Starmie ex": ["Starmie ex","Staryu","Misty","Starmie","Professor's Research","Pokeball"],
}

def fetch_meta_decks():
    name_to_id = {}
    for cid, card in CARD_DB.items():
        name_to_id.setdefault(card.name.lower(), cid)
    seeded = []
    for archetype, card_names in META_SEEDS.items():
        deck = []
        for cname in card_names:
            cid = name_to_id.get(cname.lower())
            if cid:
                copies = 2 if cname in ["Professor's Research","Pokeball","Cynthia"] else 1
                for _ in range(copies):
                    if deck.count(cid) < MAX_COPIES and len(deck) < DECK_SIZE:
                        deck.append(cid)
        deck = build_legal_deck(deck)
        v, _ = validate_deck(deck)
        if v:
            seeded.append({"deck": deck, "fitness": 0.6, "name": f"{archetype} Deck", "is_elite": 1})
            print(f"  Seeded: {archetype}")
    return seeded


def run_training(hours=8.0, max_gens=10000, db=DB_PATH, verbose=True):
    init_db(db)
    start = time.time()

    meta_seeds = fetch_meta_decks()
    generation = 0  # track for decay
    
    if verbose:
        print(f"\n{'#'*55}")
        print(f"# PTCG Pocket AI Optimizer  |  {len(CARD_DB)} unique cards")
        print(f"# pop={CTRL.population_size}  games={CTRL.games_per_eval}  mut={CTRL.mutation_rate}")
        print(f"# DB: {db}")
        print(f"{'#'*55}\n")

    deck_mem = load_memory(db)
    print(f"  Memory: {len(deck_mem)} previously tested decks loaded.")
    gen_times = []
    for generation in range(1, max_gens + 1):
        if not CTRL.running: print("\nStopped by control panel."); break
        
        # Dynamic meta seeding - decays from 33% to 5% over 200 generations
        decay_factor = max(0.05, 0.33 - (generation / 200) * 0.28)
        meta_count = int(CTRL.population_size * decay_factor)
        pop = []
        for ms in meta_seeds[:meta_count]:
            ms_copy = ms.copy(); ms_copy['fitness'] = 0.5 + random.uniform(-0.05, 0.05)
            pop.append(ms_copy)
        if time.time() - start >= hours * 3600: print(f"\nTime limit reached ({hours}h)"); break

        # Apply any pending control changes between gens
        CTRL.apply_pending()
        ctrl_snap = CTRL.snapshot()

        gs = time.time()
        pool = [d['deck'] for d in pop]
        for i, de in enumerate(pop):
            h = deck_hash(de['deck'])
            if h in deck_mem and de.get('fitness', 0) > 0.3:
                de['fitness'] = deck_mem[h] * random.uniform(0.97, 1.03)
                tag = '📦'
            else:
                de['fitness'] = evaluate_deck(de['deck'], pool, de.get('fitness', 0.5))
                deck_mem[h] = de['fitness']
                save_to_memory(db, de['deck'], de['fitness'], deck_name(de['deck']), generation)
                tag = '🔬'
            de['name'] = deck_name(de['deck'])
            if verbose and i % 10 == 0:
                print(f"  Gen {generation} eval {i+1}/{len(pop)}: {tag} {de['name']} = {de['fitness']:.3f}")

        pop.sort(key=lambda d: d['fitness'], reverse=True)
        best, avg = save_gen(db, generation, pop, ctrl_snap)
        gt = time.time() - gs; gen_times.append(gt)
        elapsed = time.time() - start
        avg_gt = sum(gen_times[-5:]) / len(gen_times[-5:])
        eta = (hours * 3600 - elapsed) / avg_gt

        # Record fitness and run self-tuning meta-optimizer
        CTRL.record_gen(generation, best['fitness'], avg)
        CTRL.auto_tune_params(generation, verbose=verbose)

        if verbose:
            snap = CTRL.snapshot()
            print(f"\n  Gen {generation} | Best: {best['name']} ({best['fitness']:.1%}) | Avg: {avg:.1%} | {gt:.1f}s | ~{eta:.0f} gens left")
            print(f"  Params: pop={snap['population_size']} games={snap['games_per_eval']} mut={snap['mutation_rate']:.3f} elite={snap['elite_percent']:.2f} auto={snap['auto_tune']}\n")

        # Breed next generation
        elite_n = max(2, int(len(pop) * CTRL.elite_percent))
        elites = pop[:elite_n]
        for e in elites: e['is_elite'] = 1
        new_pop = [copy.deepcopy(e) for e in elites]
        attempts = 0
        while len(new_pop) < CTRL.population_size and attempts < 500:
            attempts += 1
            p1 = max(random.sample(pop[:elite_n * 2], 3), key=lambda d: d['fitness'])
            p2 = max(random.sample(pop[:elite_n * 2], 3), key=lambda d: d['fitness'])
            child = crossover(p1['deck'], p2['deck']) if random.random() < CTRL.crossover_rate else copy.deepcopy(p1['deck'])
            child = mutate(child)
            v, _ = validate_deck(child)
            if v: new_pop.append({'deck': child, 'fitness': 0.5, 'name': deck_name(child), 'is_elite': 0})
        pop = new_pop

    # Final report
    print(f"\n{'='*55}\nFINAL REPORT — Top 10 Decks\n{'='*55}")
    conn = sqlite3.connect(db); c = conn.cursor()
    c.execute("SELECT deck_ids,fitness,deck_name FROM decks WHERE generation=(SELECT MAX(generation) FROM decks) ORDER BY fitness DESC LIMIT 10")
    rows = c.fetchall(); conn.close()
    for i, row in enumerate(rows):
        ids = json.loads(row[0]); counts = Counter(ids)
        print(f"\n#{i+1} {row[2]}  ({row[1]:.1%} win rate)")
        for cid, cnt in sorted(counts.items()):
            card = CARD_DB.get(cid)
            if card: print(f"    {cnt}x {card.name} [{card.set_name}]")

# ─────────────────────────────────────────────────────────────
# WEB DASHBOARD WITH LIVE CONTROLS
# ─────────────────────────────────────────────────────────────

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PTCG Pocket AI</title>
<meta http-equiv="refresh" content="10">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,sans-serif;background:#0a0a14;color:#e0e0f0;min-height:100vh}
header{background:linear-gradient(135deg deg,#1a1a3e,#2d1b69);padding:18px 28px;border-bottom:2px solid #4a3f8a;display:flex;align-items:center;gap:16px}
header h1{font-size:1.6rem;color:#c8b8ff}
header p{color:#8888bb;font-size:.85rem;margin-top:2px}
.ball{width:44px;height:44px;border-radius:50%;background:linear-gradient(180deg,#ff4444 50%,#fff 50%);border:3px solid #333;position:relative;box-shadow:0 0 15px rgba(255,100,100,.4);flex-shrink:0}
.ball::after{content:'';position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:11px;height:11px;border-radius:50%;background:#fff;border:3px solid #333}
.stats{display:flex;gap:14px;padding:14px 28px;background:#111120;flex-wrap:wrap}
.stat{background:#1a1a2e;border:1px solid #2a2a50;border-radius:10px;padding:10px 18px;min-width:130px;text-align:center}
.stat .v{font-size:1.9rem;font-weight:700;color:#a78bfa}
.stat .l{font-size:.7rem;color:#6666aa;text-transform:uppercase;letter-spacing:1px;margin-top:3px}
.badge{padding:3px 10px;border-radius:20px;font-size:.75rem;font-weight:600;background:rgba(34,197,94,.2);color:#22c55e;border:1px solid #22c55e;animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.6}}
.controls{background:#13132a;border:1px solid #2a2a50;border-radius:12px;margin:0 28px 18px;padding:18px}
.controls h2{color:#a78bfa;font-size:.85rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:14px}
.ctrl-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px}
.ctrl-item label{display:block;color:#8888bb;font-size:.72rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px}
.ctrl-item input[type=range]{width:100%;accent-color:#a78bfa}
.ctrl-item .val{color:#c8b8ff;font-weight:700;font-size:.9rem}
.ctrl-btn{background:linear-gradient(135deg,#6d5acd,#a78bfa);color:#fff;border:none;border-radius:8px;padding:10px 24px;font-size:.9rem;font-weight:600;cursor:pointer;margin-top:14px}
.ctrl-btn:hover{opacity:.85}
.ctrl-btn.stop{background:linear-gradient(135deg,#c0392b,#e74c3c)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:0 28px 18px}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.panel{background:#13132a;border:1px solid #2a2a50;border-radius:12px;overflow:hidden}
.ph{background:#1e1e3e;padding:10px 18px;font-size:.8rem;font-weight:600;color:#a78bfa;text-transform:uppercase;letter-spacing:1px;border-bottom:1px solid #2a2a50}
.dl{padding:10px}
.de{background:#1a1a2e;border:1px solid #2a2a50;border-radius:8px;padding:10px 14px;margin-bottom:7px;transition:all .2s;cursor:pointer}
.de:hover{border-color:#6d5acd;transform:translateX(3px)}
.de.elite{border-color:#f59e0b}
.de .rank{font-size:.7rem;color:#6666aa}
.de .dn{font-size:.95rem;font-weight:600;color:#c8b8ff;margin:2px 0 6px}
.wb{background:#0d0d20;border-radius:4px;height:7px;overflow:hidden}
.wf{height:100%;border-radius:4px;background:linear-gradient(90deg,#6d5acd,#a78bfa)}
.wp{font-size:.8rem;color:#a78bfa;font-weight:700;margin-top:3px;display:inline-block}
.tags{display:flex;flex-wrap:wrap;gap:3px;margin-top:5px}
.tag{padding:2px 7px;border-radius:4px;font-size:.6rem;font-weight:600;text-transform:uppercase}
.ca{padding:18px;height:270px}
.full{grid-column:1/-1}
table{width:100%;border-collapse:collapse;font-size:.82rem}
th{background:#1e1e3e;padding:9px 14px;text-align:left;color:#8888bb;font-weight:600;text-transform:uppercase;font-size:.68rem;letter-spacing:1px}
td{padding:9px 14px;border-bottom:1px solid #1a1a30}
tr:hover td{background:#1a1a2e}
.empty{padding:50px;text-align:center;color:#444466}
code{background:#1a1a3e;padding:2px 7px;border-radius:4px;color:#a78bfa;font-family:monospace}
.note{padding:6px 28px 16px;color:#333355;font-size:.72rem;text-align:center}
.Fire{background:#7c2020;color:#ff8888}.Water{background:#1a3060;color:#88aaff}
.Lightning{background:#5c4a00;color:#ffdd44}.Psychic{background:#4a1a6e;color:#dd88ff}
.Fighting{background:#4a2000;color:#ff9955}.Grass{background:#1a4a1a;color:#88ee88}
.Metal{background:#3a3a4a;color:#ccccdd}.Darkness{background:#1a1a1a;color:#aaaaaa}
.modal-bg{display:none;position:fixed;inset:0;background:rgba(0,0,0,.8);z-index:100;align-items:center;justify-content:center}
.modal-bg.open{display:flex}
.modal{background:#13132a;border:1px solid #4a3f8a;border-radius:16px;width:min(680px,95vw);max-height:85vh;overflow-y:auto}
.mh{background:#1e1e3e;padding:14px 20px;display:flex;justify-content:space-between;align-items:center;border-radius:16px 16px 0 0;position:sticky;top:0;z-index:1}
.mh h2{color:#c8b8ff;font-size:1.05rem}
.mclose{background:none;border:none;color:#8888bb;font-size:1.4rem;cursor:pointer}
.mclose:hover{color:#fff}
.mbody{padding:18px}
.msect{margin-bottom:16px}
.msect h3{color:#a78bfa;font-size:.72rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;border-bottom:1px solid #2a2a50;padding-bottom:4px}
.mu-row{display:flex;gap:10px;padding:5px 0;border-bottom:1px solid #111128;align-items:center}
.mu-name{flex:1;font-size:.85rem}
.good{color:#22c55e;font-weight:700}.bad{color:#ef4444;font-weight:700}
</style>
</head>
<body>
<header>
  <div class="ball"></div>
  <div><h1>PTCG Pocket AI — Meta Optimizer</h1><p>{{card_count}} unique cards loaded · Gen {{gens}} · Auto-refresh 10s</p></div>
</header>
<div class="stats">
  <div class="stat"><div class="v">{{gens}}</div><div class="l">Generations</div></div>
  <div class="stat"><div class="v">{{total}}</div><div class="l">Decks Tested</div></div>
  <div class="stat"><div class="v">{{best_wr}}%</div><div class="l">Best Win Rate</div></div>
  <div class="stat"><div class="v">{{avg_wr}}%</div><div class="l">Avg Win Rate</div></div>
  <div class="stat"><span class="badge">⚡ TRAINING</span><div class="l" style="margin-top:7px">Live</div></div>
</div>

<div class="controls">
  <h2>🎛 Live Controls — changes apply after current generation</h2>
  <form method="POST" action="/api/control">
  <div class="ctrl-grid">
    <div class="ctrl-item">
      <label>Population Size <span class="val" id="pv">{{ctrl_pop}}</span></label>
      <input type="range" name="population_size" min="20" max="200" value="{{ctrl_pop}}" oninput="document.getElementById('pv').textContent=this.value">
    </div>
    <div class="ctrl-item">
      <label>Games per Eval <span class="val" id="gv">{{ctrl_games}}</span></label>
      <input type="range" name="games_per_eval" min="5" max="100" value="{{ctrl_games}}" oninput="document.getElementById('gv').textContent=this.value">
    </div>
    <div class="ctrl-item">
      <label>Mutation Rate <span class="val" id="mv">{{ctrl_mut}}</span></label>
      <input type="range" name="mutation_rate" min="1" max="40" value="{{ctrl_mut_pct}}" oninput="document.getElementById('mv').textContent=(this.value/100).toFixed(2)">
    </div>
    <div class="ctrl-item">
      <label>Tournament Size <span class="val" id="tv">{{ctrl_tourn}}</span></label>
      <input type="range" name="tournament_size" min="4" max="30" value="{{ctrl_tourn}}" oninput="document.getElementById('tv').textContent=this.value">
    </div>
  </div>
  <div class="ctrl-item" style="display:flex;align-items:center;gap:8px;margin-top:14px">
    <input type="checkbox" name="auto_tune" id="at" {{AUTO_CHECK}} style="accent-color:#a78bfa;width:18px;height:18px">
    <label for="at" style="color:#c8b8ff;font-size:.9rem;text-transform:none;letter-spacing:0">🤖 Auto-tune parameters (AI optimizes itself)</label>
  </div>
  <div style="margin-top:14px">
  <button class="ctrl-btn" type="submit">Apply Changes</button>
  <button class="ctrl-btn stop" type="submit" formaction="/api/stop">Stop Training</button>
  </div>
  </form>
  {{TUNE_LOG}}
</div>

{{DECK_SECTION}}

<div class="note">Auto-refreshes every 10 seconds · Generation {{gens}} · {{card_count}} cards in pool</div>
<div class="modal-bg" id="modal" onclick="if(event.target===this)closeModal()">
<div class="modal"><div class="mh"><h2 id="m-title">Deck Details</h2><button class="mclose" onclick="closeModal()">✕</button></div>
<div class="mbody" id="m-body"><p style="color:#666;text-align:center;padding:30px">Loading...</p></div></div></div>
<script>
function openDeck(id){
  document.getElementById("modal").classList.add("open");
  document.getElementById("m-body").innerHTML='<p style="color:#8888bb;text-align:center;padding:30px">Loading...</p>';
  fetch("/api/deck/"+id).then(r=>r.json()).then(d=>{
    document.getElementById("m-title").textContent=d.name+" · "+(d.fitness*100).toFixed(1)+"% win rate";
    let h='<div class="msect"><h3>Deck Composition</h3><table style="width:100%"><tr><th style="text-align:left;color:#8888bb;padding:3px 8px;font-size:.68rem">Count</th><th style="text-align:left;color:#8888bb;padding:3px 8px;font-size:.68rem">Card</th><th style="text-align:left;color:#8888bb;padding:3px 8px;font-size:.68rem">Type</th><th style="text-align:left;color:#8888bb;padding:3px 8px;font-size:.68rem">Set</th></tr>';
    d.cards.forEach(c=>{h+=`<tr><td style="padding:4px 8px;color:#a78bfa;font-weight:700">${c.count}x</td><td style="padding:4px 8px;color:#e0e0f0">${c.name}</td><td style="padding:4px 8px;color:#8888bb;font-size:.78rem">${c.type}</td><td style="padding:4px 8px;color:#555577;font-size:.72rem">${c.set}</td></tr>`;});
    h+='</table></div>';
    if(d.best_vs&&d.best_vs.length){h+='<div class="msect"><h3>Best Matchups (decks it beats)</h3>';d.best_vs.forEach(m=>{h+=`<div class="mu-row"><span class="mu-name">${m.name}</span><span class="good">${m.wr}%</span><span style="color:#444466;font-size:.72rem">${m.games} games</span></div>`;});h+='</div>';}
    if(d.worst_vs&&d.worst_vs.length){h+='<div class="msect"><h3>Worst Matchups (watch out for)</h3>';d.worst_vs.forEach(m=>{h+=`<div class="mu-row"><span class="mu-name">${m.name}</span><span class="bad">${m.wr}%</span><span style="color:#444466;font-size:.72rem">${m.games} games</span></div>`;});h+='</div>';}
    if(!d.best_vs||!d.best_vs.length)h+='<p style="color:#444466;font-size:.8rem;margin-top:8px">Matchup data appears after more training — run longer for detailed stats.</p>';
    document.getElementById("m-body").innerHTML=h;
  }).catch(()=>{document.getElementById("m-body").innerHTML='<p style="color:#ef4444">Error loading deck.</p>';});
}
function closeModal(){document.getElementById("modal").classList.remove("open");}
document.addEventListener("keydown",e=>{if(e.key==="Escape")closeModal();});
</script>
</body></html>"""

def get_dashboard_data(db):
    tune_log = getattr(CTRL, '_tune_log', [])
    data = dict(gens=0, total=0, best_wr=0, avg_wr=0, decks=[], chart=None, best=None,
                card_count=len(CARD_DB),
                ctrl_pop=CTRL.population_size, ctrl_games=CTRL.games_per_eval,
                ctrl_mut=CTRL.mutation_rate, ctrl_mut_pct=int(CTRL.mutation_rate*100),
                ctrl_tourn=CTRL.tournament_size,
                auto_tune=CTRL.auto_tune,
                tune_log=tune_log[-8:] if tune_log else [])
    if not os.path.exists(db): return data
    conn = sqlite3.connect(db); c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM generations"); data['gens'] = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM decks"); data['total'] = c.fetchone()[0]
    if data['gens'] > 0:
        c.execute("SELECT best_fitness,avg_fitness FROM generations ORDER BY generation DESC LIMIT 1")
        row = c.fetchone()
        if row: data['best_wr'] = round(row[0]*100,1); data['avg_wr'] = round(row[1]*100,1)
    c.execute("SELECT id,deck_ids,fitness,deck_name,is_elite FROM decks WHERE generation=(SELECT MAX(generation) FROM decks) ORDER BY fitness DESC LIMIT 10")
    rows = c.fetchall()
    decks = []
    for i, row in enumerate(rows):
        ids = json.loads(row[1])
        types = list({CARD_DB[cid].pokemon_type.value for cid in ids
                     if cid in CARD_DB and CARD_DB[cid].pokemon_type and CARD_DB[cid].pokemon_type.value not in ("None","Colorless")})[:3]
        counts = Counter(ids)
        cards = [{'count':v,'name':CARD_DB[k].name,'type':CARD_DB[k].card_type.value,'set':CARD_DB[k].set_name}
                 for k,v in sorted(counts.items()) if k in CARD_DB]
        decks.append({'rank':i+1,'db_id':row[0],'name':row[3],'wr':round(row[2]*100,1),'elite':row[4],'types':types,'cards':cards})
    data['decks'] = decks
    c.execute("SELECT generation,best_fitness,avg_fitness FROM generations ORDER BY generation")
    chart_rows = c.fetchall(); conn.close()
    if len(chart_rows) >= 2:
        data['chart'] = {'gens':[r[0] for r in chart_rows],'best':[r[1] for r in chart_rows],'avg':[r[2] for r in chart_rows]}
    data['best'] = decks[0] if decks else None
    return data

def render_dashboard(data):
    # Build deck section
    ds = ""
    if data['gens'] > 0:
        deck_items = ""
        for d in data['decks']:
            elite_cls = "elite" if d['elite'] else ""
            tags = "".join(f'<span class="tag {t}">{t}</span>' for t in d['types'])
            deck_items += f"""<div class="de {elite_cls}" onclick="openDeck({d['db_id']})" style="cursor:pointer" title="Click for details">
<div class="rank">#{d['rank']} <span style="float:right;font-size:.65rem;color:#4a4a7a">click ↗</span></div>
<div class="dn">{d['name']}</div>
<div class="wb"><div class="wf" style="width:{d['wr']}%"></div></div>
<span class="wp">{d['wr']}% win rate</span>
<div class="tags">{tags}</div>
</div>"""
        chart_html = ""
        if data['chart']:
            gens_js = json.dumps(data['chart']['gens'])
            best_js = json.dumps(data['chart']['best'])
            avg_js = json.dumps(data['chart']['avg'])
            chart_html = f"""<canvas id="c"></canvas>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<script>
new Chart(document.getElementById('c').getContext('2d'),{{type:'line',data:{{labels:{gens_js},datasets:[
{{label:'Best',data:{best_js},borderColor:'#a78bfa',backgroundColor:'rgba(167,139,250,.1)',fill:true,tension:.3,pointRadius:3}},
{{label:'Avg',data:{avg_js},borderColor:'#6d5acd',fill:false,tension:.3,pointRadius:2,borderDash:[4,4]}}
]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{labels:{{color:'#9999cc',font:{{size:11}}}}}}}},scales:{{x:{{ticks:{{color:'#6666aa'}},grid:{{color:'#1a1a30'}}}},y:{{ticks:{{color:'#6666aa',callback:v=>(v*100).toFixed(0)+'%'}},grid:{{color:'#1a1a30'}},min:0,max:1}}}}}}}});
</script>"""
        best_table = ""
        if data['best']:
            rows = "".join(f"<tr><td><b>{c['count']}x</b></td><td>{c['name']}</td><td>{c['type']}</td><td>{c['set']}</td></tr>" for c in data['best']['cards'])
            best_table = f"""<div class="panel full"><div class="ph">🏆 Best Deck — {data['best']['name']} ({data['best']['wr']}%)</div>
<table><thead><tr><th>Count</th><th>Card</th><th>Type</th><th>Set</th></tr></thead><tbody>{rows}</tbody></table></div>"""
        ds = f"""<div class="grid">
<div class="panel"><div class="ph">🎯 Current Meta — Top Decks</div><div class="dl">{deck_items}</div></div>
<div class="panel"><div class="ph">📈 Training Progress</div><div class="ca">{chart_html}</div></div>
{best_table}
</div>"""
    else:
        ds = """<div class="empty" style="padding:60px"><div style="font-size:2.5rem">🔬</div>
<p>Training hasn't started yet.<br>Run: <code>venv/bin/python3 ptcgp.py train</code></p></div>"""

    # Render tune log
    if data.get('tune_log'):
        log_items = "".join(f'<div style="padding:3px 0;border-bottom:1px solid #1a1a30;font-size:.75rem;color:#a78bfa">⚡ {e}</div>' for e in reversed(data['tune_log']))
        tune_html = f'<div style="margin-top:12px"><div style="color:#8888bb;font-size:.7rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px">Auto-tune Log</div>{log_items}</div>'
    else:
        tune_html = '<div style="color:#444466;font-size:.75rem;margin-top:10px">Auto-tune log will appear after generation 10...</div>'
    html = DASHBOARD_HTML.replace("{{TUNE_LOG}}", tune_html)
    html = html.replace("{{AUTO_CHECK}}", "checked" if data.get('auto_tune', True) else "")
    html = html.replace("{{DECK_SECTION}}", ds)
    for k, v in data.items():
        if not isinstance(v, (list, dict)):
            html = html.replace("{{" + k + "}}", str(v))
    return html

def run_dashboard(db=DB_PATH, port=5000):
    try:
        from flask import Flask, Response, request, redirect
        app = Flask(__name__)

        @app.route('/')
        def index():
            data = get_dashboard_data(db)
            return render_dashboard(data)

        @app.route('/api/meta')
        def api():
            from flask import jsonify
            return jsonify(get_dashboard_data(db))

        @app.route('/api/control', methods=['POST'])
        def control():
            try:
                CTRL.queue(
                    population_size=int(request.form.get('population_size', CTRL.population_size)),
                    games_per_eval=int(request.form.get('games_per_eval', CTRL.games_per_eval)),
                    tournament_size=int(request.form.get('tournament_size', CTRL.tournament_size)),
                    mutation_rate=int(request.form.get('mutation_rate', int(CTRL.mutation_rate*100)))/100,
                    auto_tune=request.form.get('auto_tune') == 'on',
                )
                print(f"  [Control] Changes queued — will apply after current generation.")
            except Exception as e:
                print(f"  [Control] Error: {e}")
            return redirect('/')

        @app.route('/api/deck/<int:deck_id>')
        def deck_detail(deck_id):
            from flask import jsonify
            conn = sqlite3.connect(db); c = conn.cursor()
            c.execute('SELECT deck_ids,fitness,deck_name FROM decks WHERE id=?', (deck_id,))
            row = c.fetchone()
            if not row: return jsonify({'error':'not found'}), 404
            ids = json.loads(row[0]); counts = Counter(ids)
            cards = [{'count':v,'name':CARD_DB[k].name,'type':CARD_DB[k].card_type.value,'set':CARD_DB[k].set_name}
                     for k,v in sorted(counts.items()) if k in CARD_DB]
            best_vs = get_best_matchup(db, row[2])
            worst_vs = get_worst_matchup(db, row[2])
            conn.close()
            return jsonify({'name':row[2],'fitness':row[1],'cards':cards,
                           'best_vs':[{'name':r[0],'wr':round(r[1]*100,1),'games':r[2]} for r in best_vs],
                           'worst_vs':[{'name':r[0],'wr':round(r[1]*100,1),'games':r[2]} for r in worst_vs]})

        @app.route('/api/stop', methods=['POST'])
        def stop():
            CTRL.running = False
            print("  [Control] Stop requested — will stop after current generation.")
            return redirect('/')

        print(f"Dashboard running at http://localhost:{port}")
        app.run(host='0.0.0.0', port=port, debug=False)

    except ImportError:
        from http.server import HTTPServer, BaseHTTPRequestHandler
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                data = get_dashboard_data(db)
                html = render_dashboard(data).encode()
                self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(html)
            def do_POST(self):
                # Parse simple form data
                length = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(length).decode()
                params = dict(p.split('=') for p in body.split('&') if '=' in p)
                if self.path == '/api/stop':
                    CTRL.running = False
                else:
                    try:
                        CTRL.queue(
                            population_size=int(params.get('population_size', CTRL.population_size)),
                            games_per_eval=int(params.get('games_per_eval', CTRL.games_per_eval)),
                            mutation_rate=int(params.get('mutation_rate', int(CTRL.mutation_rate*100)))/100,
                        )
                    except: pass
                self.send_response(302); self.send_header('Location','/'); self.end_headers()
        print(f"Dashboard at http://localhost:{port} (no Flask — built-in server)")
        HTTPServer(('', port), Handler).serve_forever()

def run_both(hours=8.0, db=DB_PATH):
    t = threading.Thread(target=run_dashboard, args=(db,), daemon=True)
    t.start(); time.sleep(1)
    print(f"Dashboard: http://localhost:5000")
    run_training(hours=hours, db=db)

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PTCG Pocket AI Optimizer")
    sub = p.add_subparsers(dest='cmd')

    tr = sub.add_parser('train')
    tr.add_argument('--hours', type=float, default=8.0)
    tr.add_argument('--gens', type=int, default=10000)
    tr.add_argument('--db', type=str, default=DB_PATH)
    tr.add_argument('--quick', action='store_true')
    tr.add_argument('--quiet', action='store_true')

    wb = sub.add_parser('web')
    wb.add_argument('--port', type=int, default=5000)
    wb.add_argument('--db', type=str, default=DB_PATH)

    bo = sub.add_parser('both')
    bo.add_argument('--hours', type=float, default=8.0)
    bo.add_argument('--db', type=str, default=DB_PATH)

    up = sub.add_parser('update', help='Check for new cards only')

    args = p.parse_args()

    # Always load cards first
    load_cards()

    if args.cmd == 'update':
        check_for_new_cards()
    elif args.cmd == 'train':
        check_for_new_cards()
        load_cards()  # reload in case updated
        if args.quick: args.hours = 99; CTRL.population_size = 20; args.gens = 5
        run_training(hours=args.hours, max_gens=args.gens, db=args.db, verbose=not args.quiet)
    elif args.cmd == 'web':
        run_dashboard(db=args.db, port=args.port)
    elif args.cmd == 'both':
        check_for_new_cards()
        load_cards()
        run_both(hours=args.hours, db=args.db)
    else:
        p.print_help()
        print("\nExamples:")
        print("  venv/bin/python3 ptcgp.py train --quick")
        print("  venv/bin/python3 ptcgp.py train --hours 8")
        print("  venv/bin/python3 ptcgp.py both --hours 8    # train + dashboard")
        print("  venv/bin/python3 ptcgp.py update            # check new cards only")
