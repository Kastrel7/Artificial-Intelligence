# Genetic Algorithm Assignment - Donkey Kong
GitHub Link: https://github.com/Kastrel7/DonkeyKongGA

## The Problem

The problem is training an AI agent to complete a 2D recreation of the original Donkey Kong arcade game. The goal is to navigate Mario from the bottom of the screen to the top by:

- Climbing six platforms using ladders
- Avoiding barrels rolled by Donkey Kong
- Reaching the princess at the top of the level

At each step Mario must choose one of six discrete actions: RIGHT, LEFT, UP, DOWN, JUMP, or WAIT. The challenge is:

1. The correct sequence requires hundreds of precise actions in the right order
2. Mario must approach each ladder at exactly the right position before climbing
3. Barrels spawn continuously and must be avoided through timing
4. There is no feedback until Mario physically reaches a waypoint

---

A Genetic Algorithm works well for this problem because:

- **Large search space**: With 6 actions and 2000 genes, there are 6^2000 possible chromosomes -- exhaustive search is completely impractical
- **Discrete actions**: Genes are integers representing actions, not continuous floats, ruling out gradient-based methods since there is no meaningful gradient over a sequence of actions
- **Natural building blocks**: A chromosome that navigates the first two ladders contains a useful sub-sequence that should be preserved and built on -- GAs exploit this through crossover
- **Parallel evaluation**: 50 Marios run simultaneously each generation, each evaluated independently, which maps perfectly onto the population-based GA structure

---

This is a high-complexity problem because:

1. **Sparse rewards**: Mario receives no feedback until he reaches a waypoint, which may require hundreds of correct actions first
2. **Deterministic but complex environment**: Barrels spawn and roll on a fixed physics step schedule, but Mario must still evolve precise timing to avoid them -- a single wrong action at the wrong step results in death
3. **Long horizon**: The chromosome length needed to complete the full level is approximately 1500--2000 genes
4. **Combinatorial explosion**: Even small changes to early genes can completely change Mario's trajectory, making the fitness landscape rugged and non-smooth


## The Problem and the Cost Function

Twelve waypoints are placed throughout the level -- on and above each ladder, and at the princess. The score is calculated in `Player.cs` every physics step:

```csharp
private void UpdateScore()
{
    int nextIndex = highestWaypointReached + 1;

    foreach (var wp in waypoints)
    {
        if (wp.index == nextIndex)
        {
            float dist = Vector2.Distance(transform.position, wp.transform.position);
            if (dist < 1.0f)
            {
                highestWaypointReached = nextIndex;
                break;
            }
        }
    }

    float jumpPenalty = jumpCount * 2f;

    if (transform.position.y > highestGroundedY)
    {
        highestGroundedY = transform.position.y;
        Score += 5f;
    }
    else if (transform.position.y < highestGroundedY)
        Score -= 50f;

    float survivalBonus = physicsSteps * 0.01f;
    Score = (highestWaypointReached * 1000f) + survivalBonus - jumpPenalty;
}
```

The score is made up of:

- **Waypoint score**: 1000 points per waypoint reached -- the primary driver of fitness
- **Survival bonus**: 0.01 points per physics step -- acts as a tiebreaker between individuals that reach the same waypoint
- **Height reward**: +5 points each time Mario reaches a new highest Y position -- encourages upward movement
- **Height penalty**: -50 points each physics step Mario is below his highest Y -- discourages falling back down
- **Jump penalty**: -2 points per jump -- discourages random jumping
- **Death penalty**: -50 points when killed by a barrel

```csharp
public void KillPlayer()
{
    enabled = false;
    capsuleCollider.enabled = false;
    rb.linearVelocity = Vector2.zero;
    rb.bodyType = RigidbodyType2D.Static;
    spriteRenderer.color = new Color(1f, 1f, 1f, 0.5f);

    ChromosomeController ctrl = GetComponent<ChromosomeController>();
    if (ctrl != null)
        ctrl.ReportDead(Score - 50f);
}
```

Cost is the negative of score since the GA minimises cost:

```csharp
// MarioSpawner.cs
for (int i = 0; i < spawnedMarios.Count; i++)
    currentPopulation[i].cost = -spawnedMarios[i].FinalScore;
```

## The Individual

**Chromosome**

- Each individual's chromosome is a `List<int>` of length 2000
- Each gene is an integer from 0--5 mapping to one of six actions: RIGHT, LEFT, UP, DOWN, JUMP, WAIT
- Using integers rather than floats (as in the class template) is necessary -- blending two action indices produces meaningless results
- One gene fires every 6 physics steps, giving Mario enough time to physically respond before the next action

**Crossover**

- Uses single-point crossover rather than alpha blending, since blending action indices has no meaning
- A random split point is chosen at or after the lock point
- Child 1 gets parent 1's genes up to the split, then parent 2's genes after it -- child 2 gets the reverse
- The epsilon parameter (0.1) allows the split point to fall slightly outside chromosome bounds, matching the class template's exploration behaviour

**Mutation**

- Each gene in the unlocked region has a 2% chance of being replaced with a randomly chosen action
- Replaces the gene entirely rather than adding noise (as in the class template) since genes are discrete

**Ratchet / Lock Point (custom modification)**

- Once a chromosome successfully navigates Mario past a point in the level, those early genes are locked and never modified again
- The lock point advances every 10 generations to 100 genes before the all-time best individual's death gene
- Locked genes are hard-enforced at spawn time -- overwritten with the all-time best regardless of what breeding produced
- This prevents the GA from regressing and losing hard-won progress

```csharp
// GeneticManager.cs -- Individual class

public Individual(Problem prob)
{
    for (int i = 0; i < prob.numberOfGenes; i++)
        chromosome.Add(UnityEngine.Random.Range(prob.minValue, prob.maxValue));
}

public (Individual, Individual) Crossover(Individual other, float epsilon, int lockPoint = 0)
{
    Individual child1 = DeepCopy();
    Individual child2 = other.DeepCopy();

    int minPoint = Mathf.Max(lockPoint, Mathf.FloorToInt(-epsilon * chromosome.Count));
    int maxPoint = Mathf.CeilToInt((1 + epsilon) * chromosome.Count);
    int point = UnityEngine.Random.Range(
        Mathf.Clamp(minPoint, lockPoint, chromosome.Count - 1),
        Mathf.Clamp(maxPoint, lockPoint + 1, chromosome.Count)
    );

    for (int i = point; i < chromosome.Count; i++)
    {
        child1.chromosome[i] = other.chromosome[i];
        child2.chromosome[i] = chromosome[i];
    }

    return (child1, child2);
}

public void Mutate(float mutationRate, Problem prob, int lockPoint = 0)
{
    for (int i = lockPoint; i < chromosome.Count; i++)
    {
        if (UnityEngine.Random.value < mutationRate)
            chromosome[i] = UnityEngine.Random.Range(prob.minValue, prob.maxValue);
    }
}
```

Genes are executed by `ChromosomeController.cs`:

```csharp
void FixedUpdate()
{
    stepCounter++;

    if (stepCounter >= stepsPerGene)
    {
        ExecuteGene(chromosome[currentGeneIndex]);
        currentGeneIndex++;
        GenesExecuted++;
        stepCounter = 0;
    }
}

void ExecuteGene(int gene)
{
    player.ResetActions();

    switch (gene)
    {
        case 0: player.ActionRight(); break;
        case 1: player.ActionLeft();  break;
        case 2: player.ActionUp();    break;
        case 3: player.ActionDown();  break;
        case 4: player.ActionJump();  break;
        case 5: player.ActionWait();  break;
    }
}
```

---

## Running the Algorithm

**Parameters**

| Parameter         | Value     | Rationale                                                     |
|-------------------|-----------|---------------------------------------------------------------|
| Population        | 50        | All 50 run simultaneously in the Unity scene                  |
| Number of genes   | 2000      | Enough steps to complete the full level                       |
| Steps per gene    | 6         | Gives Mario time to respond to each action                    |
| Mutation rate     | 2%        | Low enough to preserve good sequences; high enough to explore |
| Crossover epsilon | 0.1       | Matches the class template                                    |
| Child factor      | 1.0       | 50 children bred per generation, then culled back to 50       |
| Ratchet interval  | 10        | Lock point advances every 10 generations                      |
| Lock window       | 100 genes | Lock set to 100 genes before all-time best death gene         |
| Time scale        | 10x       | Safe since everything runs on physics steps, not real time    |

**Modifications**

- **Discrete chromosome**: `List<int>` replaces the float array; single-point crossover replaces alpha blending
- **Step-based execution**: All movement, scoring, and barrel spawning moved from `Update` to `FixedUpdate` with physics step counters, making the simulation fully deterministic

```csharp
// Spawner.cs -- deterministic barrel spawning
private void FixedUpdate()
{
    stepCount++;

    if (stepCount == firstSpawnStep)
        Instantiate(prefab, transform.position, Quaternion.identity);
    else if (stepCount > firstSpawnStep && (stepCount - firstSpawnStep) % spawnInterval == 0)
        Instantiate(prefab, transform.position, Quaternion.identity);
}
```

- **Ratchet generation**: On every 10th generation the population is re-seeded from the all-time best with randomised tails, and one elitism copy of the best is always kept

```csharp
// GeneticManager.cs -- RatchetGeneration()
public List<Individual> RatchetGeneration(Individual best, int newLockPoint)
{
    List<Individual> seedPopulation = new List<Individual>();

    for (int i = 0; i < parameters.population; i++)
    {
        Individual seed = best.DeepCopy();
        for (int g = newLockPoint; g < seed.chromosome.Count; g++)
            seed.chromosome[g] = UnityEngine.Random.Range(problem.minValue, problem.maxValue);
        seed.cost = float.PositiveInfinity;
        seedPopulation.Add(seed);
    }

    List<Individual> children = new List<Individual>();
    int numberOfChildren = Mathf.RoundToInt(parameters.population * parameters.childFactor);
    children.Add(best.DeepCopy()); // elitism

    while (children.Count < numberOfChildren)
    {
        var (i1, i2) = GetParents(seedPopulation.Count);
        var (child1, child2) = seedPopulation[i1].Crossover(
            seedPopulation[i2], parameters.crossoverExploration, newLockPoint);
        child1.Mutate(parameters.mutationRate, problem, newLockPoint);
        child2.Mutate(parameters.mutationRate, problem, newLockPoint);
        children.Add(child1);
        children.Add(child2);
    }

    return children.GetRange(0, parameters.population);
}
```

**Training output**

```
Population: 50 | Genes: 2000 | Mutation Rate: 10.0%
Generation 0 Results: Best Score = 1880.83 | Death Gene = 480 | All-time best = 1880.83
Generation 1 Results: Best Score = 2862.10 | Death Gene = 468 | All-time best = 2862.10
Generation 2 Results: Best Score = 4852.58 | Death Gene = 609 | All-time best = 4852.58
Generation 3 Results: Best Score = 4852.58 | Death Gene = 609 | All-time best = 4852.58
Generation 4 Results: Best Score = 4852.58 | Death Gene = 609 | All-time best = 4852.58
Generation 5 Results: Best Score = 7764.82 | Death Gene = 1213 | All-time best = 7764.82
Generation 6 Results: Best Score = 7764.82 | Death Gene = 1213 | All-time best = 7764.82
Generation 7 Results: Best Score = 7764.82 | Death Gene = 1213 | All-time best = 7764.82
Generation 8 Results: Best Score = 7764.82 | Death Gene = 1213 | All-time best = 7764.82
Generation 9 Results: Best Score = 7764.82 | Death Gene = 1213 | All-time best = 7764.82
Generation 10 Results: Best Score = 7764.82 | Death Gene = 1213 | All-time best = 7764.82
Lock Point: 1113
Generation 11 Results: Best Score = 8764.81 | Death Gene = 1180 | All-time best = 8764.81
Generation 12 Results: Best Score = 10764.61 | Death Gene = 1176 | All-time best = 10764.61
Generation 13 Results: Best Score = 10764.61 | Death Gene = 1176 | All-time best = 10764.61
Generation 14 Results: Best Score = 10764.61 | Death Gene = 1176 | All-time best = 10764.61
Generation 15 Results: Best Score = 10764.61 | Death Gene = 1176 | All-time best = 10764.61
Generation 16 Results: Best Score = 10764.61 | Death Gene = 1176 | All-time best = 10764.61
Generation 17 Results: Best Score = 10764.61 | Death Gene = 1176 | All-time best = 10764.61
Generation 18 Results: Best Score = 10764.61 | Death Gene = 1176 | All-time best = 10764.61
Generation 19 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Generation 20 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Lock Point: 1113
Generation 21 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Generation 22 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Generation 23 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Generation 24 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Generation 25 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Generation 26 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Generation 27 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
Generation 28 Results: Best Score = 11760.77 | Death Gene = 1179 | All-time best = 11760.77
=== MARIO REACHED THE PRINCESS! ===
```

## Results and Conclusions

The GA successfully trained Mario to complete the full Donkey Kong level in approximately 30 generations. Key observations:

- The all-time best score improved steadily across training, with each ratchet cycle producing a clear jump in score
- The ratchet mechanism was essential -- without it, crossover would frequently destroy the genes responsible for navigating early ladders just as the algorithm was learning later ones
- Determinism was critical: before moving everything to `FixedUpdate`, the same chromosome would score differently across generations due to frame-rate-dependent timing, making the GA unable to converge

Limitations:

- The chromosome is a fixed-length open-loop sequence with no environmental feedback -- Mario cannot react to barrel positions, he must have evolved genes that happen to dodge them at the right time
- This makes the solution specific to the fixed barrel timing used in the simulation and would not generalise to different barrel patterns

- If a Mario achieves an unusually high score early in training by getting lucky, that chromosome can become the all-time best and lock a large portion of the chromosome before the population has had time to properly explore. Subsequent generations are then forced to build on a potentially poor foundation, and the ratchet prevents recovery until the lock point naturally advances

---
