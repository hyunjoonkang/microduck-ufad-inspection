# Scenes and inspection targets

| Bent | Mixed |
|---|---|
| ![Bent facility plan with 100 penetration targets](assets/bent.png) | ![Mixed facility plan with 100 penetration targets](assets/mixed.png) |
| Connected wings with a pronounced bend; four internal enclosed obstacles | Irregular boundary with six internal enclosed obstacles |

Plan legend: green dots are penetration targets; black areas are walls or enclosed obstacles; small black points are raised-floor supports; gray elements are service trays and equipment; purple segments indicate cables; the red star is the start/return location. Cable width is exaggerated for visibility.

## Three physical scenes

| Condition | Floor plan | Floor cable | Tray cable | What changes? |
|---|---|---|---|---|
| Bent, no cable | Bent | Removed | Removed | Cable geometry removed from the Bent counterpart |
| Bent, cable | Bent | Nine 5 mm cables | Nine visual cables | Reference Bent scene with service equipment |
| Mixed, cable | Mixed | Nine 5 mm cables | Nine visual cables | Different facility layout with the same equipment concept |

The Bent control removes only the nine floor cables and nine tray cables. The map, targets, capture poses and other equipment remain the same. The comparison measures the observed mission-level effect of the cable condition; a single run does not establish an isolated causal explanation for every navigation failure.

Both floor plans fit inside a **21.6 × 16.2 m bounding rectangle**. The traversable facility footprints differ: Bent is 262.80 m² and Mixed is 304.56 m². The underside of the raised-floor panels is 0.40 m high. Support pedestals follow a 0.60 m grid. Internal enclosed obstacles represent unavailable space inside the facility, rather than extra robot work zones.

## N25, N50 and N100

Each facility contains 100 penetration assemblies. N is the number of inspection targets selected for a run:

```text
N25:   first 25 selected targets
N50:   the same 25 + another 25
N100:  the same 50 + another 50
```

The subsets are nested: **N25 ⊂ N50 ⊂ N100**. A larger N adds inspection targets within the same physical scene. It does not enlarge the building or relocate existing targets. Fixed-camera installation plans are selected at N100 and reused for the smaller subsets.

The data-center cutaway in the project video explains the intended facility context. The quantitative benchmark uses the Bent and Mixed underfloor scenes specified above; the presentation scenery is not another benchmark condition.
