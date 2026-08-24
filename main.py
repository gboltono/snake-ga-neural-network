# GA of NN
import learning_snake
import snake_game_final_project_starter_game as snake_game
import random
import numpy as np
import copy
import threading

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
    p1 = pop[getParents(n, pop, fitList)]
    p2 = p1
    while p1 == p2:
        p2 = pop[getParents(n, pop, fitList)]

    return p1,p2

#1-point crossover
def onePointCross(p1,p2,layers):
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
    
def new_pop(pop,fitList,CR,MR,crossMethod, mutateMethod):
    new_pop = []
    for i in range(len(pop)):
        #select parents
        p1, p2 = selectParents(3, pop, fitList)
        child = p1
        
        #crossover
        if random.random() < CR:
            if crossMethod == 'uniform':
                child = uniformCross(p1, p2)
            if crossMethod == 'one-point':
                child = onePointCross(p1, p2, layers)

        #mutate
        if mutateMethod == 'some':
            w,b = mutateSome(child,MR,0.5)
        if mutateMethod == 'one':
            w,b = mutateOne(child)
        child.weights = w
        child.biases = b
        
        new_pop.append(child)
    return new_pop
        
layers = [10,7,5]


MR = 0.2
CR = 0.7

popsize = 100
gens = 500

pop = []

cross = ["one-point","uniform"]
mut = ['some','one']

crossMethod = 'one-point'
mutMethod = 'some'

hiddenRange = [0] + list(range(7,13))

'''
top5 = []
with open("best_params_results.txt", "w") as f:

    for crossMethod in cross:
        for mutMethod in mut:
            for i in range(7,13):
                for j in hiddenRange:
                    layers = [10,i,j,5]
                    layers = [x for x in layers if x != 0]

                    
                    #print('crossover:', crossMethod, 'mutation:', mutMethod, 'layers:', layers)
                    #f.write(f"=== Combo: crossover={crossMethod}, mutation={mutMethod}, layers={layers} ===\n")
                    #f.flush()
                    best = {}
'''

pop = gen_pop(popsize,layers)
fitList = np.zeros(len(pop))
for g in range(gens):
    print("\tGen:", g)
    bestfit = 0
    bestidx = 0
    bestscore = 0
    beststeps = 0
    
    print('\t', end = '')
    for p in range(len(pop)):
        score, steps = snake_game.run_game(pop[p])
        fitList[p] = (score * 50) + steps
        if fitList[p] > bestfit:
            bestfit = fitList[p]
            bestidx = p
            bestscore = score
            beststeps = steps
        print("-", end = "")
        #print("game:", p, "fitness:", fitList[p], 'layers:', pop[p].layers, "score:", score, "steps:", steps)
    print('pop size:', len(pop))
    
    best = {
        "fitness": bestfit,
        "score": bestscore,
        "steps": beststeps,
        "layers": layers.copy(),
        "crossover": crossMethod,
        "mutation": mutMethod,
    }
    
    pop = new_pop(pop,fitList, CR, MR,crossMethod,mutMethod)
    print("\tBEST: fitness:", bestfit, "score:", bestscore, "steps:", beststeps)

'''
                    # best of the final generation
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
'''
    

 

