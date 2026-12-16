"""Tests unitaires pour les garde-fous M2/M4/B2/F10 greffés sur `m2x` (`runtime_guards.py`)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from runtime_guards import M2XRuntimeGuards


def test_runtime_guards_m2_anti_loop_m4_f13_and_b2_freeze() -> None:
    with tempfile.TemporaryDirectory(prefix="m2x_guards_") as tmp:
        g = M2XRuntimeGuards(tmp)
        # 1. Engagement extrait du chat FR -> M4 protégé
        cid = g.on_player_chat("<chat ZeiK_0> donne moi 8 planches stp")
        assert cid is not None
        assert cid in g.cards
        assert g.cards[cid].kind == "COMMITMENT"
        g.cards[cid].validity = "✓"

        # 2. M2 casse immédiatement une boucle missing_items
        act = "<act> seq[craft oak_planks n=4; craft crafting_table; craft wooden_pickaxe]"
        res = "<res> failed 0s missing_items | need 1 oak_log"
        ev1 = g.on_turn_result(act, res)
        assert any("m2_switch" in e and "oak_log" in e for e in ev1)

        ev2 = g.on_turn_result(act, res)
        assert any("m2_switch" in e for e in ev2)
        # Invalidation ✗ enregistrée sur observation directe d'échecs répétés
        assert any(c.validity == "✗" for c in g.cards.values())

        # 3. B2 gèle un transfert give interrompu à travers redémarrage
        ev_b2 = g.on_turn_result("<act> give ZeiK_0 oak_planks n=8", "<res> interrupted 1s")
        assert any("b2_freeze" in e for e in ev_b2)
        g.close()

        # Rechargement après reconnexion : F13 passe ✓ -> ?, B2 garde le transfert gelé
        g2 = M2XRuntimeGuards(tmp)
        assert g2.cards[cid].validity == "?"
        assert len(g2.frozen_transfers()) == 1
        hdr = g2.world_header_lines()
        assert any("engagement_m4" in l for l in hdr)
        assert any("transfert_b2_gele" in l for l in hdr)
        g2.close()


if __name__ == "__main__":
    test_runtime_guards_m2_anti_loop_m4_f13_and_b2_freeze()
    print("OK: test_runtime_guards_m2_anti_loop_m4_f13_and_b2_freeze")
