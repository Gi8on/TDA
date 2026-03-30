# hw1 autor Marcin Giembicki

import random

def exc5():

    def d_inf(x, y):
        return float(max([abs(x[i] - y[i]) for i in range(len(x))]))

    def pDistance(p, A, B):
        return sum([d_inf(x, y)**p for x, y in zip(A, B)])**(1/p)

    def pWassersteinDistance(p, A, B):
        assert len(A) == len(B)
        d1 = pDistance(p, A, B)
        if len(B) < 2:
            return d1
        B[0], B[1] = B[1], B[0]
        d2 = pDistance(p, A, B)
        return min(d1, d2)

    def bottleneckDistance(p, A, B):
        assert len(A) == len(B)
        d1 = max([d_inf(x, y) for x, y in zip(A, B)])
        if len(B) < 2:
            return d1
        B[0], B[1] = B[1], B[0]
        d2 = max([d_inf(x, y) for x, y in zip(A, B)])
        return min(d1, d2)

    def display(A, B, p):
        print("pWasserstein distance between A and B", pWassersteinDistance(p, A, B))
        print("Bottleneck distance between A and B", bottleneckDistance(p, A, B))

    A = [(1,10), (2,5)]
    B = [(3,8), (4,7)]
    print("set A: ", A)
    print("set B: ", B)

    ps = [1, 4 , 10 , 100, 500]
    for p in ps:
        print("p = ", p)
        display(A, B, p)
    

def exc6():
    random.seed(0)

    def square2disc(x, y):
        dist = (x**2 + y**2)**0.5
        q = max(abs(x), abs(y)) / dist
        return (q * x, q * y)

    def randPoint():
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        return (x, y)

    N = 1000
    square = [randPoint() for _ in range(N)]

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize = (10, 5)) 

    sub1 = plt.subplot(1, 2, 1) 
    sub2 = plt.subplot(1, 2, 2) 

    sub1.scatter(*zip(*square), s=1)
    sub1.title.set_text('Square')

    disc = [square2disc(x, y) for (x, y) in square]
    sub2.scatter(*zip(*disc), s=1)
    sub2.title.set_text('Disc')

    plt.gca().set_aspect('equal')
    plt.show()

print("Excercise 5")
exc5()
print("Excercise 6 \n ###########################")
exc6()
