# Répartition de `data/sft/v2_local/train.jsonl`

**23.5 M tokens**, 49,505 échantillons, 130,899 actions.

| source | échantillons | tokens | part | actions | actions/éch. (méd.) | % actions bois | % 1re action bois |
|---|---|---|---|---|---|---|---|
| families | 22,471 | 11.69 M | 49.8 % | 58,381 | 2 | 12.2 % | 13.8 % |
| get | 6,400 | 3.51 M | 14.9 % | 22,418 | 3 | 17.4 % | 42.4 % |
| wake | 5,951 | 2.92 M | 12.4 % | 16,608 | 2 | 10.5 % | 14.6 % |
| general | 3,605 | 2.05 M | 8.7 % | 0 | 0 | 0.0 % | 0.0 % |
| session | 221 | 1.46 M | 6.2 % | 18,679 | 110 | 10.3 % | 20.8 % |
| her | 1,350 | 0.88 M | 3.7 % | 6,618 | 5 | 11.2 % | 24.1 % |
| night | 65 | 0.59 M | 2.5 % | 8,195 | 132 | 10.5 % | 16.9 % |
| knowledge | 9,442 | 0.38 M | 1.6 % | 0 | 0 | 0.0 % | 0.0 % |

- bois : **12.4 %** des actions, **19.3 %** des premières actions ; `chop` : 16270

Verbes les plus fréquents : `craft` 23.5 %, `mine` 22.5 %, `chop` 12.4 %, `fight` 5.9 %, `explore` 4.9 %, `flee` 4.0 %, `build` 4.0 %, `eat` 4.0 %, `goto` 2.9 %, `store` 2.3 %, `descend` 1.8 %, `place` 1.7 %, `wait` 1.6 %, `give` 1.5 %, `strip_mine` 1.4 %
