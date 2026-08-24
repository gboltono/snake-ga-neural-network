# GA of NN
import learning_snake
import snake_game_final_project_starter_game as snake_game
import random
import numpy as np
import copy
import threading
import queue

def gen_pop(size,layers):
    pop = []
    for i in range(size):
        net = learning_snake.NeuralNetwork(layers = layers)
        pop.append(net)
    return pop

def flatten(net):
    flat_weights = []
    flat_biases = []
    for weights in net.weights:
        flat_weights.extend(weights.flatten())
    for biases in net.biases:
        flat_biases.extend(biases.flatten())
    #rint('fbiases',flat_biases)
    return flat_weights, flat_biases


def unflatten(child, flat_weights,flat_biases):
    
    #print('flat_biases',flat_biases)
    flat_weights = np.array(flat_weights)
    flat_biases = np.array(flat_biases)
    assert len(flat_weights) == sum(w.size for w in child.weights)
    assert len(flat_biases) == sum(b.size for b in child.biases)

    child_weights = []
    idx = 0
    for weights in child.weights:
        size = weights.size
        new_weights = flat_weights[idx:idx+size].reshape(weights.shape)
        child_weights.append(new_weights)
        idx += size

    child_biases = []
    idx = 0
    for biases in child.biases:
        size = biases.size
        new_biases = flat_biases[idx:idx+size].reshape(biases.shape)
        child_biases.append(new_biases)
        idx += size
    
    return child_weights, child_biases

def getParents(n, pop, fitList):
    parIdxes = []
    for i in range(n):
        idx = random.randint(0,len(fitList)-1)
        parIdxes.append(idx)

    maxFit = 0
    bestIdx = parIdxes[0]
    for pi in parIdxes:
        if fitList[pi] > maxFit:
            bestIdx = pi
            maxFit = fitList[pi]
    return bestIdx

def selectParents(n, pop, fitList):
    idx1 = getParents(n, pop, fitList)
    idx2 = idx1
    while idx2 == idx1:
        idx2 = getParents(n, pop, fitList)
    return idx1, idx2

#1-point crossover
def onePointCross(p1,p2,layers, p1idx, p2idx, fitList):
    child = learning_snake.NeuralNetwork(layers = layers)
    inputs = p1.inputs
    
    p1weights, p1biases = flatten(p1)
    p2weights, p2biases = flatten(p2)

    wIdx = random.randint(0,len(p1weights)-1)
    bIdx = random.randint(0,len(p1biases)-1)
    
    child_weights = p1weights[:wIdx] + p2weights[wIdx:]
    child_biases = p1biases[:bIdx] + p2biases[bIdx:]

    child_weights, child_biases = unflatten(child, child_weights, child_biases)
    child.weights = child_weights
    child.biases = child_biases

    # Test child fitness
    '''
    child_score, child_steps = snake_game.run_game(child)
    p1_score = fitList[p1idx]
    p2_score = fitList[p2idx]
    print(f"\t  Parents: {p1_score}, {p2_score} -> Child: {child_score}")
    '''
    
    for w, layer_size in zip(child.weights, zip(layers[:-1], layers[1:])):
        assert w.shape == layer_size
    return child

def uniformCross(p1,p2):
    p1weights, p1biases = flatten(p1)
    p2weights, p2biases = flatten(p2)
    for i in range(len(p1weights)):
        x = random.random()
        if x < 0.5:
            child_weights.append(p1weights[i])
        else:
            child_weights.append(p2weights[i])
    child_biases = []
    for i in range(len(p1biases)):
        x = random.random()
        if x < 0.5:
            child_biases.append(p1biases[i])
        else:
            child_biases.append(p2biases[i])

    child_weights, child_biases = unflatten(child, child_weights, child_biases)
    child.weights = child_weights
    child.biases = child_biases
    for w, layer_size in zip(child.weights, zip(layers[:-1], layers[1:])):
        assert w.shape == layer_size
    return child
        
# 1/10 chance that each weight / bias mutates
def mutateSome(child, MR,sigma):
    weights = child.weights
    biases = child.biases
    for w in range(len(weights)):
        for weight in range(len(weights[w])):
            if random.random() < MR:
                weights[w][weight] += random.gauss(0,sigma)
    for b in range(len(biases)):
        for bias in range(len(biases[b])):
            if random.random() < MR:
                biases[b][bias] += random.gauss(0,sigma)
                
    return weights, biases
    

def mutateOne(child):
    ''' MUTATE ONLY 1 RANDOM WEIGHT AND BIAS '''
    wi = random.randint(0, len(child.weights) - 1)
    w_shape = child.weights[wi].shape
    
    bi = random.randint(0, len(child.biases) - 1)
    b_shape = child.biases[bi].shape

    w_row = random.randint(0, w_shape[0] - 1)
    w_col = random.randint(0, w_shape[1] - 1)

    b_row = random.randint(0, b_shape[0] - 1)
    

    child.weights[wi][w_row, w_col] += np.random.normal(0, sigma)
    child.biases[bi][b_row] += np.random.normal(0, sigma)
    
    return child.weights, child.biases
    
def new_pop(pop,fitList,CR,MR,crossMethod, mutateMethod,n):
    new_pop = []
    for i in range(len(pop)):
        #select parents
        p1idx, p2idx = selectParents(n, pop, fitList)
        p1 = pop[p1idx]
        p2 = pop[p2idx]
        
        child = p1
        
        #crossover
        if random.random() < CR:
            if crossMethod == 'uniform':
                child = uniformCross(p1, p2)
            if crossMethod == 'one-point':
                child = onePointCross(p1, p2, layers, p1idx, p2idx, fitList)

        #mutate
        if mutateMethod == 'some':
            w,b = mutateSome(child,MR,0.1)
        if mutateMethod == 'one':
            w,b = mutateOne(child)
        child.weights = w
        child.biases = b
        
        new_pop.append(child)
    return new_pop

def thread_function(q, p, pop):
    score, steps = snake_game.run_game(pop[p])
    fitness = (score * 1000) + (steps * 0.1)

    # PROGRESSIVE REWARDS:
    if score == 0:
        fitness = steps * 0.1  # Minimal reward for staying alive
    elif score == 1:
        # Reward efficiency for getting first fruit
        efficiency = 1000 - steps  # Fewer steps = better
        fitness = 5000 + efficiency  # Base 5000 + efficiency bonus
    elif score == 2:
        # Bigger jump for second fruit
        fitness = 15000 + (2000 / max(steps, 1))  # Reward fewer steps
    elif score == 3:
        fitness = 30000 + (3000 / max(steps, 1))
    else:
        # Exponential reward for more fruits
        fitness = (score ** 3 * 1000) + (10000 / max(steps/score, 1))
    
    q.put((p, fitness, score, steps)) #queue has values: thread_id, fitness, score, steps
    '''
    if fitList[p] > bestfit:
        bestfit = fitList[p]
        bestidx = p
        bestscore = score
        beststeps = steps
    '''
    #print("-", end = "")

#layers = [10,7,5]


MR = 0.1
CR = 0.7

popsize = 4
gens = 1000

pop = []

n = 20 #n-ary tourament for parents

cross = ["one-point","uniform"]
mut = ['some','one']
hiddenRange = [0] + list(range(7,13))

top5 = []
with open("results_1000.txt", "w") as f:
    x = 0
    for crossMethod in cross:
        for mutMethod in mut:
            for i in range(7,13):
                for j in hiddenRange:
                    x += 1
                    layers = [10,i,j,5]
                    layers = [x for x in layers if x != 0]
                    pop = gen_pop(popsize,layers)
                    fitList = np.zeros(len(pop))
                    print('Combination', x, '| crossover:', crossMethod, 'mutation:', mutMethod, 'layers:', layers)
                    f.write(f"=== Combo: crossover={crossMethod}, mutation={mutMethod}, layers={layers} ===\n")
                    f.flush()
                    best = {}
                    for g in range(gens):
                        # Adaptive crossover rate
                        if g < 50:  # Early generations: explore
                            CR = 0.7
                        elif g < 150:  # Middle generations: balance
                            CR = 0.4
                        else:  # Late generations: exploit
                            CR = 0.2
                        print("\tGen:", g)
                        bestfit = 0
                        bestidx = 0
                        bestscore = 0
                        beststeps = 0
                        
                        print('\t', end = '')

                        threads = []
                        q = queue.Queue()
                        
                        for p in range(len(pop)): 
                            thread = threading.Thread(target=thread_function, args=(q, p, pop))
                            threads.append(thread)
                            thread.start()
                        # Wait for all threads to complete
                        for thread in threads:
                            thread.join()

                        fitList = np.zeros(len(pop))
                        
                        # Retrieve results from the queue
                        while not q.empty():
                            thread_id, fitval, score, steps = q.get()
                            if fitval> bestfit:
                                bestfit = fitval
                                bestidx = thread_id
                                bestscore = score
                                beststeps = steps
                                
                            fitList[thread_id] = fitval

                        '''
                        print(f"\t  DEBUG - First 5 fitList values: {fitList[:5]}")
                        print(f"\t  DEBUG - Best fitness {bestfit} at index {bestidx}")
                        print(f"\t  DEBUG - fitList[{bestidx}] = {fitList[bestidx] if bestidx < len(fitList) else 'OUT OF BOUNDS'}")

                        # Check if ALL values are the same
                        unique_vals = len(np.unique(fitList))
                        if unique_vals < 5:
                            print(f"\t  ⚠️ WARNING: Only {unique_vals} unique fitness values!")
                            print(f"\t  Most common: {np.bincount(fitList.astype(int)).argmax()}")
                        '''
                                
                        best_individual = copy.deepcopy(pop[bestidx])

                        
                        best = {
                            "fitness": bestfit,
                            "score": bestscore,
                            "steps": beststeps,
                            "layers": layers.copy(),
                            "crossover": crossMethod,
                            "mutation": mutMethod,
                        }

                        old_pop = pop
                        pop = new_pop(pop,fitList, CR, MR,crossMethod,mutMethod,n)
                        print("\tBEST: fitness:", round(bestfit,2), "score:", bestscore, "steps:", beststeps)

                    #display the best game for each combination
                    snake_game.run_game(best_individual, show = True)
                    
                    #best of the final generation
                    if len(top5) < 5:
                            top5.append(copy.deepcopy(best))

                    else:
                        # Find worst entry
                        worst = min(top5, key=lambda x: x["fitness"])

                        # Replace only if new is better
                        if best["fitness"] > worst["fitness"]:
                            top5.remove(worst)
                            top5.append(copy.deepcopy(best))
                        
                    # After final generation, print and write best network for this combo
                    print("\n>>> Best of final generation:")
                    for k, v in best.items():
                        print(f"{k}: {v}")
                        f.write(f"{k}: {v}\n")
                    f.write("\n")
                    print("\n")  # blank line for readability
                    f.flush()

    print('top 5:')
    f.write("top 5:\n")
    for i, net in enumerate(top5):
        print(f"{i})")
        f.write(f"{i})\n")
        for param, value in net.items():
            print(f"\t{param}: {value}")
            f.write(f"\t{param}: {value}\n")
    f.flush()

snake_game.quit_game()

    

 

