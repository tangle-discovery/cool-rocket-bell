# Method, results and checks

## The question

The engine is HYPROB DEMO-0A of the Italian Aerospace Research Centre: 55 bar, oxygen to methane 3.4, 1.92 kg/s of methane that enters the wall at 110 K and 80 bar. The wall is the copper alloy CuCrZr. Can it stay under 700 °C with channels a metal printer can make and at most 10 bar of pressure lost?

Printing rules: wall at least 0.8 mm, ribs at least 0.7 mm, channels 0.8 to 4.8 mm wide and at least 0.8 mm high, overhang at most 45 degrees.

## Results

The best of each family. "First" comes from `solver.py` and was recomputed. "Second" is from the original run of `independent_check2.py` with CoolProp.

| Family | Design | Channels | First, °C | Second, °C | Pressure lost, first / second, bar |
|---|---|---|---|---|---|
| Spiral, the winner | `PL043` | 112 | 514.9 | 529.3 | 9.38 / 9.64 |
| Spiral, less pressure lost | `SP0542` | 104 | 535.0 | 549.9 | 8.18 / 8.39 |
| Straight | `PL005` | 112 | 539.9 | 556.4 | 9.63 / 9.86 |
| Branching | `PL077` | 68 at the throat | 543.0 | 574.3 | 8.98 / 9.12 |
| Lattice | `PL122` | 74 | 577.0 | 610.7 | 9.56 / 9.73 |

In the winner the methane reaches the throat (270 mm) at -54 °C, and the wall there is at 386 °C. At 181 mm the methane is at 69 °C, and it leaves at 279 °C. The hottest wall is at 121 mm. The channels wind at 38.8 degrees near the injector end and relax to 22.2.

## Commands

Run them in `solver/`. All but the last two need only Python 3.10 or newer.

- `python3 solver.py PL043`: solve one design from `designs.csv`.
- `python3 check_designs.py`: solve all 2,613 in Python and in the page's own code. Needs Node. About 30 seconds.
- `python3 wide_search.py`: repeat the wide search. It gives back all 2,240 of its rows exactly.
- `python3 generate_stl.py PL043 bell.stl`: write the 3D model. Needs numpy and trimesh. The winner comes out watertight, with 99,232 faces and 5.4 kg of alloy.
- `python3 benchmark_check1.py`: compare with published numbers. Needs CoolProp.
- `python3 independent_check2.py`: the second calculation. Needs numpy and CoolProp.

## Checks

1. **Pressure.** Against six published water tests on the real 96-channel part, the solver is off by 3.5% on average. This was recomputed with the density and thickness of water typed in by hand in place of CoolProp.
2. **Wall temperature.** With the simple Bartz formula for the heat, the published case comes out at 815 K where the Italian team's simulation has 611.5 K, 33% too hot. That formula chose the winner. The original run also fed in the published heat curve and landed within 0.3% of the peak. The curve is missing from the files, so that part cannot be repeated here.
3. **Second calculation.** It cuts the wall into a grid at each station and asks CoolProp for the methane directly. In the original run it differed by 2.4% on average, in kelvin, over eight designs. Run again with the page's methane table in place of CoolProp, it gave 528.9 °C for the winner, and the five designs above differed by 1.8 to 3.8%.

## Open

- **Roughness.** The solver assumes 15 micrometres. At 25 the winner loses about 10.7 bar in the first calculation, over the limit. `SP0542` leaves more room.
- **The injector end.** The formula assumes the full flame temperature from the first millimetre.
- **Life.** Staying under 700 °C says nothing about how many firings the thin wall survives.
- **Early rows.** In 106 rows whose names start with `D`, the table holds an older solver's numbers. `peak_x_m` is 0 where it was not recorded.

## Sources

- Ricci, Battista, Fragiacomo. *Energies* 2022, 15, 4190. [doi.org/10.3390/en15124190](https://doi.org/10.3390/en15124190)
- Ricci, Battista, Fragiacomo. *Aerospace* 2021, 8, 151. doi.org/10.3390/aerospace8060151
- Romano, Ricci, Battista. *Aerotecnica Missili & Spazio* 2024. doi.org/10.1007/s42496-024-00214-8
- De Groh, Ellis, Loewenthal. *J. Mater. Eng. Perform.* 2008, 17, 594. doi.org/10.1007/s11665-007-9175-3
- Bartz. *Jet Propulsion* 1957, 27, 49. Setzmann and Wagner. *J. Phys. Chem. Ref. Data* 1991, 20, 1061.
