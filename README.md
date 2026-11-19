

![pangolin](pangolin-logo.png)

Practically, Pangolin aims to be **the world's friendliest probabilistic programming language**. As a research project, it is a quest for ultimate perfection in the art of constructing and manipulating expression graphs.

## Links

* [Installation](INSTALL.md) (or `pip install pangolin`)
* [API docs](https://justindomke.github.io/pangolin/)
* [Changelog](CHANGELOG.md)
* [Demos](/demos)

## Why Pangolin is better than (or at least different from) other probabilistic programming languages

The rest of this page is a tutorial/polemic in the form of a series of vignettes. The code in each is independent.

- [Easy things are easy](#easy-things-are-easy)
- [Easy things are easy](#easy-things-are-easy-1)
- [Easy things are easy](#easy-things-are-easy-2)
- [Easy things are easy](#easy-things-are-easy-3)
- [Did we mention that easy things are easy?](#did-we-mention-that-easy-things-are-easy)
- [A radically simple IR](#a-radically-simple-ir)
- [An ecosystem, not a framework](#an-ecosystem-not-a-framework)
- [You can look at the IR](#you-can-look-at-the-ir)
- [You can also graph the IR](#you-can-also-graph-the-ir)
- [No horrible string labels](#no-horrible-string-labels)
- [String labels are not forbidden](#string-labels-are-not-forbidden)
- [You have `vmap`](#you-have-vmap)
- [You have PyTrees](#you-have-pytrees)
- [You have `scan`](#you-have-scan)
- [Make you a `loop`](#make-you-a-loop)
- [Automatic deferred inference](#automatic-deferred-inference)
- [A skeptical but pragmatic view of broadcasting](#a-skeptical-but-pragmatic-view-of-broadcasting)
- [A skeptical but pragmatic view of indexing](#a-skeptical-but-pragmatic-view-of-indexing)
- [It’s immutable](#its-immutable)
- [Make a new interface](#make-a-new-interface)
- [You have Blackjax](#you-have-blackjax)
- [You have JAX](#you-have-jax)
- [You have PyTorch](#you-have-pytorch)
- [You have Rust (soon)](#you-have-rust-soon)
- [Make a new backend](#make-a-new-backend)
- [Goodbye cruft](#goodbye-cruft)

### Easy things are easy

Say $z \sim \mathrm{normal}(-3, 2)$. What is the variance of $1/(1+z^2)$?

``` python
from pangolin import interface as pi
from pangolin.blackjax import var

z = pi.normal(-3, 2)
print(var(1/(1+z**2)))
```

    0.07411521

That’s easy. It’s not exact, because `var` is using general-purpose numerical methods, not attempting a symbolic solution. (The exact answer is approximately `0.0643`.) If you want more accuracy, you can do this:

``` python
print(var(1/(1+z**2), num_samples = 10**6))
```

    0.06436625

### Easy things are easy

Say $z \sim \mathrm{normal}(0, 2)$ and $x \sim \mathrm{normal}(z, 1)$. What is $\mathbb{E}[z \vert x = 5]$?

``` python
from pangolin import interface as pi
from pangolin.blackjax import E

z = pi.normal(0, 2)
x = pi.normal(z, 1)
print(E(z, x, 5))
```

    4.056597

### Easy things are easy

Say a drunkard starts at $0$. Every minute, there’s a 90% chance they stumble forward 1 meter and a 10% chance stumble backwards 9 meters. Where are they half an hour later?

``` python
from pangolin import interface as pi
from pangolin.blackjax import sample

position = pi.constant(0)
for t in range(30):
    a = pi.bernoulli(0.9)
    position += a + (1-a) * -9

position_samps = sample(position)

from matplotlib import pyplot as plt
import numpy as np
plt.hist(position_samps, bins=np.arange(-70, 70, 10),
    density=True, histtype='step');
plt.xlabel('meters');
plt.ylabel('probability');
```

![](README_files/figure-commonmark/cell-5-output-1.png)

### Easy things are easy

Say $z \sim \mathrm{dirichlet}(a)$ for $a=[1,2,3]$. What is the Fisher information $I(a) = \mathbb{E} [(\nabla \log p(z|a)) (\nabla \log p(z|a))^\top]$?

``` python
from pangolin import interface as pi
from pangolin.blackjax import E

def outer_product(x,y):
    """
    Notation uses indices, but the computation is vectorized.
    """
    
    @pi.loop
    def result(i=x.shape[0], j=y.shape[0]):
        return x[i] * y[j]
    
    return result

a = pi.constant([2.0, 3.0, 4.0])
z = pi.dirichlet(a)
l = pi.log_prob(pi.dirichlet)
g = pi.grad(l, 1)(z, a)
I = E(outer_product(g, g))
print(I)
```

    [[ 0.52539045 -0.11540747 -0.11681696]
     [-0.11540747  0.29496142 -0.12986103]
     [-0.11681696 -0.12986103  0.17044045]]

### Did we mention that easy things are easy?

Say you have a dataset $(x_1, y_1) \cdots (x_N, y_N)$, where $x_n \in \mathbb{R}^2$ and $y_n \in \mathbb{R}$. Define a regression model with $w \sim \mathrm{normal}(0, I)$, $s \sim \mathrm{lognormal}(0,1)$, and $y_n \sim \mathrm{normal}(w^\top x_n, s)$. What is the posterior distribution of $w$ given the dataset?

``` python
from pangolin import interface as pi
from pangolin.blackjax import sample

x = [[-1.0, 0.1], [0.0, -0.1], [1.0, 0.1]]
y_obs = [-0.5, 0.1, 0.5]

w = pi.normal([0, 0], 1)
s = pi.lognormal(0, 1)
y = [pi.normal(w @ xn, s) for xn in x]
w_samps = sample(w, y, y_obs)

from matplotlib import pyplot as plt
plt.plot(w_samps[:,0], w_samps[:,1], '.', alpha=0.15)
plt.xlim([-5, 5])
plt.ylim([-5, 5])
plt.xlabel('$w_0$')
plt.ylabel('$w_1$');
```

![](README_files/figure-commonmark/cell-7-output-1.png)

### A radically simple IR

Pangolin’s core idea is to organize everything around a pristine intermediate representation (IR) with just two types of objects:

1.  An `Op` represents a deterministic function or a distribution, like “addition” or “constant” or “normal distribution”.

2.  An `RV` contains one `Op` and a tuple of parent `RV`.

Other than details of the various `Op` types, that’s the [whole IR](https://justindomke.github.io/pangolin/ir.html). It’s defined in a [single file](https://github.com/justindomke/pangolin/blob/main/pangolin/ir.py).

If you want to, you can define a model explicitly in terms of `RV`s and `Op`s.

``` python
from pangolin import ir
a = ir.RV(ir.Constant(1.5))
b = ir.RV(ir.Constant(2.5))
z = ir.RV(ir.Beta(), a, b)
x = ir.RV(ir.Bernoulli(), z)
print(repr(z.op))
print(repr(x.op))
print(repr(x.parents[0] == z))
```

    Beta()
    Bernoulli()
    True

Note that the IR only *represents* a set of dependent random variables. The above code doesn’t actually “do” anything, other than create a little directed graph with Op labels on each node.

### An ecosystem, not a framework

That IR might look quite obvious. What’s the big deal? It’s this: Different parts of Pangolin only communicate using the IR. This enforces a extreme “abstraction discipline”. For example, Pangolin’s interface provides a more ergonomic way to create the same model as in the previous section.

``` python
from pangolin import interface as pi
z = pi.beta(1.5, 2.5)
x = pi.bernoulli(z)
print(repr(z.op))
print(repr(x.op))
print(repr(x.parents[0] == z))
```

    Beta()
    Bernoulli()
    True

But under the hood, this code is still just producing `RV`s and `Op`s, just like the code in the previous section. And Pangolin’s backends just take `RV`s as inputs. So this would work for `z` and `x` created using the interface or created directly via the IR.

``` python
from pangolin.blackjax import sample
z_samps = sample(z, x, 0, num_samples=10**5) # p(z | x == 0.0)
print(sum(z_samps) / len(z_samps)) # exact answer: 2/3
```

    0.3015107

The interface and the backends never import each other and have no way of knowing that the other exists. This makes it easy to change the interface, to make the interface user-configurable, to inspect models, to transform models, and to implement different backends.

### You can look at the IR

To make it convenient to create models, Pangolin’s interface provides various features like automatic coersion of constants, broadcasting, and functional combinators like `vmap`, `scan`, `loop`, `grad`, `log_prob`, etc.

These things are powerful and concise. But when using them, you may wonder what’s really happening. Pangolin’s design guarantees that the final result is always just a graph of RVs. So you can examine them to see exactly what’s happening.

``` python
from pangolin import interface as pi
z = pi.normal([0,1,2], 3)
x = pi.normal(z, [4,5,6])
pi.print_upstream(x, locals())
```

    shape | statement
    ----- | ---------
    (3,)  | a = [0 1 2]
    ()    | b = 3
    (3,)  | z ~ vmap(normal, [0, None], 3)(a, b)
    (3,)  | c = [4 5 6]
    (3,)  | x ~ vmap(normal, [0, 0], 3)(z, c)

Here, `print_upstream` shows that three constant RVs are implicitly being created for the parameters that were passed in. Also, note that while the *interface* supports broadcasting, the IR does not, because the IR is designed to be simple and ultra-legible. Hence `z` and `x` have ops that are explicitly vmapped normal distributions. (More on vmap below.)

### You can also graph the IR

You can also draw a graph of all your RVs in magestic unicode. (Lines always go down and to the right.)

``` python
from pangolin import interface as pi
x = pi.constant([1, 2, 3])
y = pi.constant(4)
z = x/(x + y**2)
pi.graph_upstream(z, locals())
```

    ○     (3,) [1 2 3] ← x
    │
    │ ○   ()   4 ← y
    │ │
    │ │ ○ ()   2
    │ │ │
    │ └─○ ()   pow
    │   │
    ├───○ (3,) vmap(add, [0, None], 3)
    │   │
    └───○ (3,) vmap(div, [0, 0], 3) ← z

It can even handle crossings. (`┼` always indicates a “pure crossing”)

``` python
from pangolin import interface as pi
a = pi.exponential(1.0)
b = pi.exponential(a)
c = pi.exponential(a+b)
d = pi.exponential(a+b+c)
pi.graph_upstream(d, locals())
```

    ○     () 1.
    │
    ○     () exponential ← a
    │
    ├─○   () exponential ← b
    │ ├┐
    ├─┼┴○ () add
    │ │ │
    └─○ │ () add
      │ │
      ○ │ () exponential ← c
      │₁│₀
      └─○ () add
        │
        ○ () exponential ← d

It’s not clear how useful this really is. But it is fun.

### No horrible string labels

In Pyro/NumPyro/PyMC/TFP, random variables are tagged with strings with commands like `x = sample('x', Normal(0, 1))`. We don’t like this.

In Pangolin, a random variable is just a mathematical object and doesn’t have a name. Instead, it’s assumed that you will use organize organize random variables into normal Python containers like lists or tuples or dicts.

``` python
from pangolin import interface as pi
from pangolin.blackjax import E

scale = pi.constant(1.5)
z = [pi.normal(i, scale) for i in range(2)]  # a list!
x = tuple(pi.normal(zi, scale) for zi in z)  # a tuple!
x_obs = (5.0, 10.0)                          # a tuple matching x!
E_z = E(z, x, x_obs)
print(E_z)                                   # a list matching z!
```

    [Array(2.450667, dtype=float32), Array(5.5273967, dtype=float32)]

See? No strings. Instead, when you call inference (`E`), you provide a container of RVs of interest (`z`) plus a container of observed RVs (`x`) with a matching container of observed values (`x_obs`). The output is a container of values matching the RVs of interest (`E_z`).

You can still pretty-print the IR. `print_upstream` will look into your containers, find all the `RV`s, and then find all ancestor `RV`s and print them in a math-like form.

``` python
pi.print_upstream(x, locals())
```

    shape | statement
    ----- | ---------
    ()    | a = 0
    ()    | scale = 1.5
    ()    | z[0] ~ normal(a, scale)
    ()    | x[0] ~ normal(z[0], scale)
    ()    | b = 1
    ()    | z[1] ~ normal(b, scale)
    ()    | x[1] ~ normal(z[1], scale)

Seeing `x[0]` and `z[1]`, you might worry that Pangolin is using some dark magics to record the names of the Python variables RVs are being assigned to. Not so! All that’s happening is that `print_upstream` takes an optional mapping from string names to collections of variables. Python itself already maintains such a mapping (that’s what a namespace is) and gives it to you when you run `locals()`.

If you don’t provide any mapping, then all the names are all auto-generaed.

``` python
pi.print_upstream(x)
```

    shape | statement
    ----- | ---------
    ()    | a = 0
    ()    | b = 1.5
    ()    | c ~ normal(a, b)
    ()    | d ~ normal(c, b)
    ()    | e = 1
    ()    | f ~ normal(e, b)
    ()    | g ~ normal(f, b)

Or—though it’s not clear why you would do this—you can also provide your own artisanal mapping. If your mapping includes values thar aren’t upstream RVs (like `locals()` does) they’re just ignored.

``` python
names = {'kittycat': [z, x], 'puppy': 'this does nothing'}
pi.print_upstream(x, names)
```

    shape | statement
    ----- | ---------
    ()    | a = 0
    ()    | b = 1.5
    ()    | kittycat[0][0] ~ normal(a, b)
    ()    | kittycat[1][0] ~ normal(kittycat[0][0], b)
    ()    | c = 1
    ()    | kittycat[0][1] ~ normal(c, b)
    ()    | kittycat[1][1] ~ normal(kittycat[0][1], b)

### String labels are not forbidden

If you absolutely must have string labels like in Numpyro et al., that’s fine. Just put your RVs into a dict.

``` python
from pangolin import interface as pi
from pangolin.blackjax import E

rvs = {}
def sample(name, rv):
    rvs[name] = rv
    return rv

scale = sample('scale', pi.constant(1.5))
z = [sample(f'z{i}', pi.normal(i, scale)) for i in range(2)]
x = [pi.normal(zi, scale) for zi in z]
print(E(rvs, x, [5.0, 10.0]))
```

    {'scale': Array(1.5000001, dtype=float32), 'z0': Array(2.5235064, dtype=float32), 'z1': Array(5.454861, dtype=float32)}

We think this is terrible, but we won’t question your values. How you organize your RVs is your business.

### You have `vmap`

We love [JAX](https://docs.jax.dev/en/latest/). Arguably, JAX’s greatest feature is [vmap](https://docs.jax.dev/en/latest/_autosummary/jax.vmap.html), which allows you to map a function over arrays of inputs using vectorized hardware instructions, without having to think about loops or broadcasting.

NumPyro is built on JAX and *sort of* supports vmap, but only sort of. (You can vmap deterministic functions, but not anything containing a sample statement.) In Pangolin, you can vmap whatever you want.

``` python
from pangolin import interface as pi
from pangolin.blackjax import E
import numpy as np

def cool_function(a, b, c):
    assert a.shape == b.shape == ()
    assert c.shape == (2,)
    x = pi.normal(a, b)
    y = pi.multi_normal(np.ones(2), np.eye(2))
    assert x.shape == ()
    assert y.shape == (2,)
    return x, y

a = pi.constant([0,1,2])
b = pi.constant([3,4,5])
c = pi.constant([[6,7], [8,9], [10,11]])

x_vec, y_vec = pi.vmap(cool_function)(a,b,c)

print(x_vec.shape)
print(y_vec.shape)
```

    (3,)
    (3, 2)

The final result is still just RVs. It’s just that those RVs contain individual vmapped `Op`s. This is how Pangolin lives up to the promise of having an IR that’s “just `RV`s and `Op`s”, while still supporting full vmap.

``` python
pi.print_upstream([x_vec, y_vec], locals())
```

    shape  | statement
    ------ | ---------
    (3,)   | a = [0 1 2]
    (3,)   | b = [3 4 5]
    (3,)   | x_vec ~ vmap(normal, [0, 0], 3)(a, b)
    (2,)   | c = [1. 1.]
    (2, 2) | d = [[1. 0.] [0. 1.]]
    (3, 2) | y_vec ~ vmap(multi_normal, [None, None], 3)(c, d)

Compositional usage of multiple vmaps is of course also allowed.

``` python
from pangolin import interface as pi
from pangolin.blackjax import E
import numpy as np

def dist(a, b):
    assert a.shape == b.shape == ()
    x = pi.normal(a, b)
    return x

a = pi.constant([[0,1,2],[4,5,6]])
b = pi.constant([3,4,5])
dist_vectorized = pi.vmap(dist)
dist_double_vectorized = pi.vmap(dist_vectorized, [0, None])
x_array = dist_double_vectorized(a,b)

print(x_array.shape)
```

    (2, 3)

This works because vmap is a *functional combinator*. Conceptually, it takes a function

``` text
f: (container of RVs)
   -> (container of RVs)
```

and returns a function

``` text
vmap(f): (container of RVs with extra dimensions)
   -> (container of RVs with extra dimensions)
```

Nothing tricky is needed to apply it more than once.

### You have PyTrees

Another thing we love about JAX is the idea that combinators like vmap shouldn’t just work on functions that take individual arrays as inputs. They should work with functions that take [PyTrees](https://docs.jax.dev/en/latest/pytrees.html), i.e. nested combinations of your favorite Python containers like lists and tuples and and dicts.

For example, take a function that maps a nested dict/list to a nested tuple/dict.

``` python
from pangolin import interface as pi
from pangolin.blackjax import E
import numpy as np

def fun(inputs):
    a = inputs['a']
    b0 = inputs['b'][0]
    b1 = inputs['b'][1]
    assert a.shape == b0.shape == b1.shape == ()

    x = pi.bernoulli(a)
    y = pi.bernoulli(b0)
    z = pi.bernoulli(b1)
    return (x, {'c':y, 'd': z})
```

Now, let’s vmap that function only over the *second element* in the list inside the dict inside the input.

``` python
params = {}
params['a'] = pi.constant(0.0)
params['b'] = [pi.constant(.1), pi.constant([.2,.3,.4])]

# hold params['a'] constant
# hold params['b'][0] constant
# map params['b'][1] over axis 0
in_axes = {'a': None, 'b': [None, 0]}

output = pi.vmap(fun, in_axes)(params)
pi.print_upstream(output, locals())
```

    shape | statement
    ----- | ---------
    ()    | params['a'] = 0.
    (3,)  | output[0] ~ vmap(bernoulli, [None], 3)(params['a'])
    ()    | params['b'][0] = 0.1
    (3,)  | output[1]['c'] ~ vmap(bernoulli, [None], 3)(params['b'][0])
    (3,)  | params['b'][1] = [0.2 0.3 0.4]
    (3,)  | output[1]['d'] ~ vmap(bernoulli, [0], 3)(params['b'][1])

String labels bad, PyTrees good. (But again, string labels are in some sense just a special case of a PyTree, namely a single flat dict where all keys are strings.)

### You have `scan`

You can use `scan` to compactly represent a sequence of dependent variables.

``` python
from pangolin import interface as pi
from pangolin.blackjax import E, std

init = pi.constant(1)
x = pi.scan(lambda last: pi.bernoulli(.99*last), length=1000)(init)

E_x = E(x)

from matplotlib import pyplot as plt
plt.plot(E_x, label='mean')
plt.xlabel('iter')
plt.ylabel('E(x[iter])')
plt.legend();
```

![](README_files/figure-commonmark/cell-24-output-1.png)

This is represented in the IR by an Op that represents a repeated function.

``` python
pi.print_upstream(x)
```

    shape   | statement
    ------- | ---------
    ()      | a = 1
    (1000,) | b ~ scan(composite(1, [0.99, mul, bernoulli], [[], [1, 0], [2]]), 1000, [])(a)

Again, `scan` is a functional combinator. Conceptually, you can think of

``` python
x = scan(fun, length=L)(init, A, B, C)
```

as being equivalent to this, except not unrolled:

``` python
carry = init
x = []
for l in range(L):
    carry = fun(carry, A[l,...], B[l,...], C[l,...])
    x.append(carry)
```

You can also give scan an `in_axes` argument to map over different axes of `A`, `B`, and `C`.

For now, Pangolin only supports an [APL](https://en.wikipedia.org/wiki/APL_(programming_language))-style scan with a function that produces a single RV. (A JAX-style scan allows functions that produce a PyTree of values. But this turns out to cause problems with Pangolin’s fundamental abstraction of only having `RV`s and `Op`s.)

### Make you a `loop`

Vmap and scan are great. We like them. But sometimes they can be hard to understand. For example, can you tell what this is doing?

``` python
from pangolin import interface as pi

A = pi.constant([1,2])
B = pi.constant([3,4,5])
C = pi.constant([6,7,8,9])

X = pi.vmap(
    pi.vmap(
        pi.vmap(
            lambda a, b, c : pi.scan(lambda prev: pi.normal(prev, a/c), 10)(b),
            [None, 0, None]
        ),
        [None, None, 0],
    ),
    [0, None, None]
)(A,B,C)
```

No? How about this?

``` python
from pangolin import interface as pi

A = pi.constant([1,2])
B = pi.constant([3,4,5])
C = pi.constant([6,7,8,9])

@pi.loop
def Y(prev, i=2, j=4, k=3, t=pi.seq(10)):
    if t is None:
        return A[i]/C[j]
    return pi.normal(prev[i,j,k,t-1], B[k])

assert Y.shape == (2, 4, 3, 10)
```

Conceptually, you can translate that into the following (except without unrolling)

``` python
import numpy as np
from pangolin import interface as pi
from pangolin import ir

A = [1,2]
B = [3,4,5]
Y = np.empty([2,4,3,10], dtype=ir.RV)
for i in range(2):
    for j in range(4):
        for k in range(3):
            for t in range(10):
                if t == 0:
                    prev = A[i]/C[j]
                else:
                    prev = Y[i,j,k,t-1]
                Y[i,j,k,t] = pi.normal(prev, B[k])
```

Note that there is no `loop` Op in the IR. `loop` is ultimately just a more convenient way to produce RVs with vmapped and scanned Ops. So adding it to the interface required zero change to the backends.

(We admit that it’s somewhat strange to use `def Y(...)` to create a random variable named `Y`, rather than a function. If you hate that, feel free to split it up into `def fun(...)` and `Y = pi.loop(fun)`. Also, if you hate using default arguments like `def Y(prev, i=2)` to choose an axis sizes, you can do it as `Y = pi.loop(fun, i=2)` instead.)

### Automatic deferred inference

Often, in Bayesian inference, you have some training data $(x_1, y_1) \cdots (x_N, y_N)$, which you’d like to use to compute a posterior over some unknown $z$. Then, given some test inputs $x'_1 \cdots x'_M$, you’d like to predict the corresponding outputs $y'_1 \cdots y'_M$.

Mathematically, you just need to do inference on $p(y' | y)$. But *computationally*, you don’t want to do MCMC or whatever over $y'$ because it’s high-dimensional. Instead, what you should do is *first* do inference over $z$ (ignoring $y'$) and then use that posterior approximation to do inference over $y'$ (ignoring $y$). You often end up needing to do that second part yourself.

``` python
# do not do (this is the bad version)
from pangolin import interface as pi
import pangolin
import numpy as np

# data
x_train = pi.constant([0.1, 0.3, 0.5, 0.6, 0.7, 0.9])
y_train_obs = pi.constant([0.2, 0.4, 0.6, 0.5, 0.7, 0.8])
x_test = np.linspace(0,1,100)

# model
z = pi.normal(0,1)
y_train = pi.normal(z*x_train, .25)

# inference
z_samps = pangolin.blackjax.sample(z, y_train, y_train_obs)

# this is the bad part
y_test_samps = z_samps[None,::10] * x_test[:,None] + np.random.randn(len(x_test), len(z_samps)//10)

# plot
from matplotlib import pyplot as plt
plt.plot(x_test, y_test_samps, 'y.', alpha=0.1);
plt.plot(x_train, y_train_obs,'.')
plt.xlabel('x');
plt.ylabel('y');
```

![](README_files/figure-commonmark/cell-29-output-1.png)

To avoid needing to do this kind of stuff with your bare hands, Stan has a special [`generated quantities`](https://mc-stan.org/docs/cmdstan-guide/generate_quantities_config.html) block with a different syntax. Numpyro has an experimental [`predictive`](https://num.pyro.ai/en/v0.2.0/utilities.html) utility, while PyMC has [`sample_posterior_predictive`](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.sample_posterior_predictive.html). Just sample from $p(y' | y)$. It’s fine.

``` python
# this is the good version
from pangolin import interface as pi
import pangolin
import numpy as np

# data
x_train = pi.constant([0.1, 0.3, 0.5, 0.6, 0.7, 0.9])
y_train_obs = pi.constant([0.2, 0.4, 0.6, 0.5, 0.7, 0.8])
x_test = np.linspace(0,1,100)

# model
z = pi.normal(0,1)
y_train = pi.normal(z*x_train, .25)

# inference
z_samps = pangolin.blackjax.sample(z, y_train, y_train_obs)

# model
z = pi.normal(0,1)
y_train = pi.normal(z*x_train, 1)
y_test = pi.normal(z*x_test, 1)

# inference
y_test_samps = pangolin.blackjax.sample(y_test, y_train, y_train_obs)
```

The reason this is fine is that `blackjax.sample` analyzes the graph of RVs and automatically “defers” inference for any variables without observed descendants. After sampling the others, those variables are “filled” in using fast/exact ancestor sampling. So, even though `z` is scalar and `y_test` has 100 dimensions, doing inference on `z` and `y_test` together barely takes any extra time compared to just `z`.

``` python
import time

t0 = time.time()
pangolin.blackjax.sample(z, y_train, y_train_obs)
t1 = time.time()
pangolin.blackjax.sample([z, y_test], y_train, y_train_obs)
t2 = time.time()

print("time for z", t1-t0)
print("time for z and y", t2-t1)
```

    time for z 1.188521146774292
    time for z and y 1.8395767211914062

### A skeptical but pragmatic view of broadcasting

Broadcasting has a place. This is nice:

``` python
from pangolin import interface as pi

x = pi.normal([0.2, 0.5, 0.7], 2.0)
```

If `pi.normal` only accepted scalars, then you’d have to do something like this:

``` python
means = pi.constant([0.2, 0.5, 0.7])
std = pi.constant(2.0)
x = pi.vmap(pi.normal, [0, None])(means, std)
```

That would be bad. Still, our view is that broadcasting is overly (ab)used in modern array languages in an attempt to fill a gap left by weak control flow constructs. For example, we think this is bad:

``` python
import numpy as np
from numpyro import distributions as dist

N = 3
M = 4
D = 2

means = np.random.randn(N, D)
scales = np.random.randn(M, D, D)
covs = scales @ scales
assert means.shape == (N, D)
assert covs.shape == (M, D, D)

d = dist.MultivariateNormal(means[:,None,:], covs[None,:,:,:]) # !?
print(d.batch_shape)
print(d.event_shape)
print(d.shape())
```

    (3, 4)
    (2,)
    (3, 4, 2)

Pangolin doesn’t allow that kind of thing, because Pangolin loves legibility and believes in functional combinators. So, for multivariate operators, you must vectorize explicitly.

``` python
means = pi.constant(means)
covs = pi.constant(covs)

@pi.loop
def z(n=N, m=M):
    return pi.multi_normal(means[n,:], covs[m,:,:])

print(z.shape)
```

    (3, 4, 2)

To emphasize, `pi.multi_normal(a, b)` only works when `a` is a 1D array, and `b` is a 2D array. Anything else triggers an error. We claim this is good, because because it means you never need to worry. Any time you see `pi.multi_normal(a, b)`, it effectively comes with a free `assert a.ndim==1` and `assert b.ndim==2`.(Also, Pangolin has no `batch_shape` or `event_shape`. We think those are bad, too.)

Of course, that’s just the philosophy for the builtin functions in the default interface. You can create your own functions where broadcasting works however you like.

Now, *scalar* functions like addition or `pi.normal`, support broadcasting, because it’s too painful to do without. (We’ve tried.) But by default, Pangolin’s interface only supports “simple” broadcasting of scalars against arrays and arrays against other arrays of exactly the same size. This is the model used by [BUGS](https://en.wikipedia.org/wiki/OpenBUGS) and [JAGS](https://mcmc-jags.sourceforge.io/) and [Stan](https://mc-stan.org/).

So, *by default*, this fails:

``` python
from pangolin import interface as pi

a = pi.constant(np.ones([42]))
b = pi.constant(np.ones([5, 42]))

try:
    a+b
except ValueError as e:
    print("We got a ValueError, as expected.")
    print(e)
```

    We got a ValueError, as expected.
    Can't broadcast shapes (42,) and (5, 42) with broadcasting=SIMPLE

But Pangolin is pragmatic. If you want, you can temporarily enable APL-esque “rank” broadcasting over missing dimensions at the start of a shape. Or, you can enable full NumPy-style broadcasting over singleton dimensions.

``` python
from pangolin import interface as pi

a = pi.constant(np.ones([42]))
b = pi.constant(np.ones([5, 42]))

with pi.overload(broadcasting="rank"):
    print((a+b).shape)

c = pi.constant(np.ones([3, 1, 42]))
d = pi.constant(np.ones([5, 42]))

with pi.overload(broadcasting="numpy"):
    print((c+d).shape)
```

    (5, 42)
    (3, 5, 42)

The theory is that it’s best to use limited broadcasting most of the time, so that code is simple and legible, and only enable fancy broadcasting when needed.

If you love NumPy-style broadcasting, that’s fine. You can make that the default.

``` python
import pangolin
pi = pangolin.interface.Interface(broadcasting="numpy")

a = pi.constant(np.ones([3, 1, 42]))
b = pi.constant(np.ones([5, 42]))
print((a+b).shape)
```

    (3, 5, 42)

Or, you can turn broadcasting off completely `broadcasting="off"`. It’s up to you.

### A skeptical but pragmatic view of indexing

We’re skeptical of broadcasting. NumPy indexing takes broadcasting and layers additional complexity on top. So you can imagine what we think of NumPy indexing.

For example…

``` python
import numpy as np

a = np.random.randn(10,20,30,40)
x = np.random.randint(10, size=(7,))
y = np.random.randint(10, size=(5,7))

b = a[:, x, y, :]
c = a[:, x, :, y]

assert b.shape == (10, 5, 7, 40) # ok
assert c.shape == (5, 7, 10, 30) # eh!?
```

After running that, which of the following is true?

1.  `c[i, j, k, l] == a[i, x[k], j, y[k, l]]`
2.  `c[i, j, k, l] == a[i, x[l], j, y[k, l]]`
3.  `c[i, j, k, l] == a[k, x[i], l, y[i, j]]`
4.  `c[i, j, k, l] == a[k, x[j], l, y[i, j]]`

It’s the first one. No, wait! It’s the last one. (Or is it?)

Pangolin tries to resolve this complexity both at the IR level and the interface level. At the IR level, Pangolin only supports *scalar* indexing, with all dimensions indexed. No slices, no broadcasting, no slices, no missing indices, no nothing.

``` python
from pangolin import ir
a = ir.RV(ir.Constant([[1.1, 2.2, 3.3],[4.4, 5.5, 6.6]]))

i = ir.RV(ir.Constant(0))
j = ir.RV(ir.Constant(1))
k = ir.RV(ir.Constant([0,1]))

b = ir.RV(ir.Index(), a, i, j) # OK!

print("b is fine. has shape", b.shape)

try:
    ir.RV(ir.Index(), a, i) # missing index, no
except ValueError as e:
    print("We got a ValueError, as expected")
    print(e)

try:
    ir.RV(ir.Index(), a, i, k) # vector index: no
except ValueError as e:
    print("We got a ValueError, as expected")
    print(e)
```

    b is fine. has shape ()
    We got a ValueError, as expected
    Indexed RV with 2 dims with 1 indices.
    We got a ValueError, as expected
    Index requires scalar indices

This makes backends easy to implement, and keeps the IR simple, explicit, and backend-independent.

Of course, the *interface* alows slices and array-shaped indices and so on. It’s just that, in the IR, these become vmaps over scalar indexing operations..

``` python
from pangolin import interface as pi
x = pi.constant([1.1, 2.2, 3.3, 4.4])
y = x[[2,0,3]]
z = x[:]
pi.print_upstream((y, z), locals())
```

    shape | statement
    ----- | ---------
    (4,)  | x = [1.1 2.2 3.3 4.4]
    (3,)  | a = [2 0 3]
    (3,)  | y = vmap(index, [None, 0], 3)(x, a)
    (4,)  | b = [0 1 2 3]
    (4,)  | z = vmap(index, [None, 0], 4)(x, b)

At the *interface* level, Pangolin defaults to ultra-simple and ultra-legible orthogonal indexing, inspired by a famous [NumPy enhancement proposal](https://numpy.org/neps/nep-0021-advanced-indexing.html) (if such a thing can be famous). In addition, Pangolin requires that all axes are indexed. So if you see `u = z[x,y]` then you know that `z.ndim == 2` and `u.ndim == x.ndim + y.ndim`, always. (You can use `u = z[x, ...]` if you don’t want to specify all the dimensions.)

In addition, Pangolin supports a “scalar vectorized” indexing mode: If `x` is a random variable with 3 dimensions, then `x.vindex[a,b,c]` behaves like a scalar function of `a`, `b`, and `c`, where they are all broadcast using the current scalar broadcasting rules.

We believe that separate orthogonal and scalar vectorized modes cover 95% of use cases, while remaining simple and foolproof. The remaining cases can still be handled with `vmap` or `loop` or whatever.

(Also, Pangolin doesn’t need nearly as much fancy indexing as other PPLs, because in Pangolin you’re supposed to use explicit functional combinators instead of doing crazy things with batch shapes everywhere.)

### It’s immutable

Maybe this should go without saying, but Pangolin is immutable.

``` python
from pangolin import ir

a = ir.RV(ir.Constant(1.5))

try:
    a.op = ir.Constant(2.5)
except TypeError as e:
    print("got TypeError, as expected")
    print(e)
```

    got TypeError, as expected
    RVs are immutable after init.

This goes for every object you touch, in every part of Pangolin: Nothing ever changes after creation. This makes things more foolproof, and is part of how Pangolin achieves its JAX-like compositionality.

(Technically, it’s not possible to 100% enforece immutability in Python. You can mutate things using escape hatches like `__dict__`. But have no reason to do that, and you won’t do it accidentally.)

### Make a new interface

Say that you love short function names, ultra-confusing implicit broadcasting with multivariate operators, and positive feedback. You can make an interface tailored to your needs. It’s not even hard. Start with this:

``` python
import pangolin
from pangolin import ir
import numpy as np

class EncouragingInterface:
    def const(self, value):
        print("you made a constant!")
        op = ir.Constant(value)
        return ir.RV(op, interface=self)
    
    def add(self, a: ir.RV, b: ir.RV):
        print("you added two constants!")
        return ir.RV(ir.Add(), a, b, interface=self)
    
    def mvn_simple(self, loc: ir.RV, cov: ir.RV):
        print("a multivariate normal! well done!")
        op = ir.MultiNormal()
        return ir.RV(op, loc, cov, interface=self)

    def mvn_batch(self, loc, cov):
        print("a batched multivariate normal! amazing!")
        op = ir.VMap(ir.MultiNormal(), [0, 0])
        return ir.RV(op, loc, cov, interface=self)

    def mvn(self, loc, cov):
        if loc.ndim == 1 and cov.ndim == 2:
            return self.mvn_simple(loc, cov)
        elif loc.ndim == 2 and cov.ndim == 3:
            return self.mvn_batch(loc, cov)
        else:
            raise ValueError("huh?")

    def get_attribute(self, x, name):
        if name == 'number_of_elements':
            import math
            return math.prod(x.shape)
        if name == 'assert_shape':
            def check(shape):
                assert x.shape == shape
            return check
```

Voilà, you can now create batched or unbatched multivariate normals using the same three characters:

``` python
pi = EncouragingInterface()

a = pi.const(np.zeros(2))
b = pi.const(np.eye(2))
c = pi.mvn(a,b)

ir.print_upstream(c, locals())

d = pi.const(np.stack([np.zeros(2)]*10))
e = pi.const(np.stack([np.eye(2)]*10))
f = pi.mvn(d, e)

ir.print_upstream(f, locals())
```

    you made a constant!
    you made a constant!
    a multivariate normal! well done!
    shape  | statement
    ------ | ---------
    (2,)   | a = [0. 0.]
    (2, 2) | b = [[1. 0.] [0. 1.]]
    (2,)   | c ~ multi_normal(a, b)
    you made a constant!
    you made a constant!
    a batched multivariate normal! amazing!
    shape      | statement
    ---------- | ---------
    (10, 2)    | d = [[0. 0.] [0. 0.] ... [0. 0.] [0. 0.]]
    (10, 2, 2) | e = [[[1. 0.] [0. 1.]] [[1. 0.] [0. 1.]] ... [[1. 0.] [0. 1.]] [[1. 0.] [0. 1.]]]
    (10, 2)    | f ~ vmap(multi_normal, [0, 0])(d, e)

Inference, of course, still works with no changes.

``` python
c_samps = pangolin.blackjax.sample(c)
f_samps = pangolin.blackjax.sample(f)

print(c_samps.shape)
print(f_samps.shape)
```

    (1000, 2)
    (1000, 10, 2)

For the most part, an “interface” is just a namespace with a bunch of functions in it. The only trick is being able to change the behavior of random variables, e.g. infix notation like this:

``` python
x = pi.const(1)
y = pi.const(2)
z = x + y
```

    you made a constant!
    you made a constant!
    you added two constants!

This works, without subclassing `RV`, because `RV`s have an optional `interface` attribute and `RV`s translate `x+y` into `x.interface.add(x,y)`. This also works for `x @ y` and `x[...]` and `x.T` and so on. You can even add completely new properties or functions to `RV`s through the `get_attribute` function, as we did above.

``` python
x = pi.const([[1,2,3],[4,5,6]])
print(x.number_of_elements)
x.assert_shape((2,3))
```

    you made a constant!
    6

The `interface` property is never examined by backends. It’s not part of the mathematical meaning of the IR, just a tag to enable some vital syntactic sugar.

Pangolin’s default interface is actually quite small (it’s a [single file](https://github.com/justindomke/pangolin/blob/main/pangolin/interface.py)). All the heavy lifting is done by an interface-independent library of [functional combinators](https://justindomke.github.io/pangolin/functional.html) that could be used with a different interface just as well. You could even define an interface in another language.

### You have Blackjax

[Blackjax](https://blackjax-devs.github.io/blackjax/) is a well-regarded library with many algorithms for inference on models defined in JAX. Pangolin’s [blackjax](https://justindomke.github.io/pangolin/blackjax.html) module provides a convenient way to access these.

``` python
from pangolin import interface as pi
from pangolin import blackjax
from scipy.stats import truncnorm

z = pi.uniform(0, 1)
x = pi.normal(z, 1)
x_obs = 1.0

exact = truncnorm.mean(-x_obs, 1 - x_obs, loc=x_obs, scale=1)

default = blackjax.E(z, x, x_obs) # default: NUTS
nuts    = blackjax.nuts.E(z, x, x_obs, num_samples=1000)
vi      = blackjax.fullrank_vi.E(z, x, x_obs, num_samples=1000)
path    = blackjax.pathfinder.E(z, x, x_obs, num_samples=1000)

print("exact  ", exact)
print("default", default)
print("nuts   ", nuts)
print("vi     ", vi)
print("path   ", path)
```

    exact   0.5401377707135734
    default 0.55949897
    nuts    0.54174954
    vi      0.53285086
    path    0.4860764

It’s also reasonably easy to wrap new other blackjax methods. (Create a function analogous to [`run_nuts`](https://justindomke.github.io/pangolin/blackjax.html#pangolin.blackjax.run_nuts) and then wrap it with [`blackjax_calculate`](https://justindomke.github.io/pangolin/blackjax.html#pangolin.blackjax.blackjax_calculate).)

### You have JAX

Or perhaps you’d like to create your own inference algorithms in Jax? No problem: Pangolin is happy to compile your density into a plain JAX function to sample or evaluate probabilities, with no trace of Pangolin itself remaining.

``` python
from pangolin import interface as pi
from pangolin import jax_backend
import jax

z = pi.normal(0, 1)
x = pi.normal(z * np.ones(3), 1)

log_prob = jax_backend.ancestor_log_prob(z, x)
print(log_prob(1.0, [0.0, 1.0, 2.0]))

sample = jax_backend.ancestor_sampler([z, x])
key = jax.random.PRNGKey(0)
print(sample(key))
```

    -5.175754
    [Array(-2.4424558, dtype=float32), Array([-4.5786314, -1.3777577, -2.3712146], dtype=float32)]

Now `log_prob` and `sample` and plain JAX functions, with no trace of Pangolin remaining. You can do `jax.vmap` or `jax.jit` or whatever you like.

``` python
keys = jax.random.split(key, 20)
z_samps, x_samps = jax.jit(jax.vmap(sample))(keys)
print(z_samps.shape)
print(x_samps.shape)
```

    (20,)
    (20, 3)

### You have PyTorch

The same thing also works with PyTorch, allowing you to share models with people who insist on using PyTorch.

``` python
from pangolin import interface as pi
from pangolin import torch_backend
import torch

z = pi.normal(0, 1)
x = pi.normal(z * np.ones(3), 1)

log_prob = torch_backend.ancestor_log_prob(z, x)
print(log_prob(torch.tensor(1.0), torch.tensor([0.0, 1.0, 2.0])))

sample = torch_backend.ancestor_sampler([z, x])
print(sample())
```

    tensor(-5.1758)
    [tensor(-1.0695), tensor([-1.2261, -0.9157, -0.7115])]

The PyTorch backend has a few limitations due to limitations in PyTorch itself: It does not support the multinomial op, and cannot handle *vmapped sampling* of the Beta, Student-T, Dirchlet, Wishart, or MultiNormal Ops. (These are fully supported without vmap, and also support vmapped log-probabilities, which covers most use cases.)

### You have Rust (soon)

Pangolin has an experimental Rust backend. On models with latent discrete variables, we’ve found it to typically be several orders of magnitude faster than any Python-based backend. (TBD)

### Make a new backend

Creating a new backend isn’t particularly difficult. The JAX and Torch backends are each single files of ~1000 lines, most of which is documentation or boilerplate. (Lest it do something horrible, tell your AI agent to copy the design of the JAX backend.)

### Goodbye cruft

We apologize for complaining about NumPyro so much. (NumPyro is a major insipration.) That said, let’s complain about NumPyro one last time.

``` python
import numpyro
from numpyro import distributions as dist
import jax
import numpy as np

def model(x_obs=None):
    z = numpyro.sample('z', dist.Normal(0, 1))
    x = numpyro.sample('x', dist.Normal(z, 1), obs=x_obs)

mcmc = numpyro.infer.MCMC(numpyro.infer.NUTS(model),
    num_warmup = 1000, num_samples = 1000, progress_bar=False)

mcmc.run(jax.random.PRNGKey(0))
z_prior_samps = mcmc.get_samples()['z']
mcmc.run(jax.random.PRNGKey(0), x_obs = 7.0)
z_post_samps = mcmc.get_samples()['z']

print(np.mean(z_prior_samps))
print(np.mean(z_post_samps))
```

    -0.023089556
    3.5186832

This shows three core design decisions we find un-friendly, namely:

1.  Variables need to be tagged with string names.
2.  Random variables need to be wrapped up into a “model” function.
3.  Observed data is provided when creating the random variable with an `obs` argument, *inside* that model function, with tricky `None` stuff for when they shouldn’t be observed after all.

Pangolin has none of that.

``` python
import pangolin
from pangolin import interface as pi
import numpy as np

z = pi.normal(0, 1)
x = pi.normal(z, 1)

z_prior_samps = pangolin.blackjax.sample(z)
z_post_samps = pangolin.blackjax.sample(z, x, 7.0)

print(np.mean(z_prior_samps))
print(np.mean(z_post_samps))
```

    0.03333722
    3.4707727
