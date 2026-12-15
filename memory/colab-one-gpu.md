---
name: colab-one-gpu
description: Colab n'accepte qu'UN GPU à la fois sur ce compte — créer une 2e session GPU tue la précédente sans prévenir (constaté 2026-12-15)
metadata:
  type: reference
---

Constaté le 2026-12-15 : sessions L4 `k2` (20:16), `granite` (20:39), `ling` (21:03) créées l'une après l'autre avec
`colab new` → à 21:10 seule `ling` existait (`k2` « lost (404/401) », `granite` disparue), `colab usage` = 1
assignation. Explique aussi la VM A100 `mini` « disparue » le 2026-11-20 (perdue quand `k2` a été créée).
A100 souvent « Service Unavailable » le soir, H100 refusé (pas de droit) ; CPU OK.

**How to apply:** sur Colab, un seul run GPU à la fois, enchaîner les modèles dans la même VM ; le parallélisme
passe par OVH (crédit d'essai 200 € jusqu'au 2027-01-15, `~/.ovh.conf`, voir [[environments]]) ou vast. Toujours
rapatrier `/content/sync/<tag>.tgz` sur le PC en boucle (sinon tout est perdu avec la VM). Voir [[colab-unlimited]].
