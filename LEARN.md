# LEARN.md — the probability behind this repo

This file explains every idea used in the code, from scratch, in the
order that is easiest to learn them (not the order of the modules).
Read a section, then read the matching module, then try the interview
questions at the end out loud. If you can explain each section
without looking, you can defend this repo in an interview.

**Contents**

0. The one idea behind the whole repo
1. Toolkit: expectation, variance, standard error, first-step analysis
2. Bayes' theorem and base rates (`mcquant/bayes.py`)
3. Pattern waiting times: HH vs HT (`mcquant/pattern_waiting.py`)
4. Gambler's ruin (`mcquant/gamblers_ruin.py`)
5. Option pricing and Black-Scholes (`mcquant/black_scholes.py`)
6. Interview questions with model answers
7. Extensions to try next

---

## 0. The one idea behind the whole repo

Monte Carlo means: **replace an expectation you cannot compute
directly with the average of many simulated samples.** If $X$ is a
random quantity and you want $E[X]$, simulate $X_1, \dots, X_N$ and
report

$$\hat{\mu} = \frac{1}{N} \sum_{i=1}^{N} X_i.$$

Two facts make this useful rather than hand-wavy:

1. **The law of large numbers** says $\hat{\mu} \to E[X]$ as
   $N \to \infty$.
2. **The standard error** tells you how far off you typically are:
   $\text{SE} = \sigma / \sqrt{N}$, where $\sigma$ is the standard
   deviation of $X$. Error shrinks like $1/\sqrt{N}$ — to halve the
   error you need four times the samples. This single fact is
   probably the most-tested idea in quant interviews.

Every module here pairs a simulation with a problem whose exact
answer is known, so you can *measure* the error instead of trusting
it. That is also how professionals test pricers: benchmark the
simulation against a closed form before trusting it on problems
without one.

---

## 1. Toolkit

### Expectation and variance

The **expectation** $E[X]$ is the probability-weighted average of
$X$'s values. The **variance** $\text{Var}(X) = E[(X - E[X])^2]$
measures spread; its square root is the standard deviation $\sigma$.

Two properties you will use constantly:

- **Linearity:** $E[X + Y] = E[X] + E[Y]$, always, no independence
  needed. (Expected profit over 100 plays = 100 × expected profit
  per play.)
- **Variance of a sum of independents adds:** if $X, Y$ are
  independent, $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y)$.
  Standard deviations do *not* add — variances do. This is why the
  standard error of a mean is $\sigma/\sqrt{N}$: the sum has
  variance $N\sigma^2$, dividing by $N$ scales variance by $1/N^2$,
  leaving $\sigma^2/N$.

### The geometric distribution (waiting for a first success)

Flip a coin with heads probability $p$ until the first head. The
waiting time $W$ satisfies $P(W = k) = (1-p)^{k-1} p$, and

$$E[W] = \frac{1}{p}.$$

Quick derivation (first-step analysis, see below): let $E = E[W]$.
Condition on the first flip: with probability $p$ you are done in 1
flip; with probability $1-p$ you have used 1 flip and are back where
you started. So $E = p \cdot 1 + (1-p)(1 + E)$, giving $E = 1/p$.
For a fair coin, $E[W] = 2$. The geometric distribution is
*memoryless*: having waited 10 flips for a head, your expected
remaining wait is still $1/p$. Patterns of length > 1 are **not**
memoryless — that is the whole HH vs HT story (Section 3).

### First-step analysis (the master trick)

Almost every derivation in this repo uses one move:

> To find an unknown quantity $f(\text{state})$, condition on the
> first step: $f(s) = \sum_{\text{outcomes}} P(\text{outcome}) \cdot
> (\text{cost of step} + f(\text{next state}))$. This gives linear
> equations in the unknowns; solve them.

Waiting times (Section 3) and gambler's ruin (Section 4) are both
solved exactly this way. When an interviewer asks an expectation
question about a process, "let me set up first-step equations" is
very often the intended solution.

### Martingales (light introduction)

A **martingale** is a process whose expected future value, given
everything so far, equals its current value: a fair game. Your
fortune betting $1 per fair coin flip is a martingale. The key
consequence (optional stopping, in the cases here): if the game must
end, $E[\text{final fortune}] = \text{starting fortune}$. Section 4
uses this to get the ruin probability in one line. You do not need
the full theory for this repo — just the idea "fair game ⇒ expected
final value = current value."

---

## 2. Bayes' theorem and base rates

**The question.** A disease affects 1% of people. A test has 99%
sensitivity (detects the disease when present) and a 5%
false-positive rate. You test positive. How likely are you sick?

**Bayes' theorem** reverses a conditional probability:

$$P(D \mid +) = \frac{P(+ \mid D)\, P(D)}{P(+ \mid D)\, P(D) + P(+ \mid \neg D)\, P(\neg D)} = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} = \frac{0.0099}{0.0594} = \frac{1}{6} \approx 16.7\%.$$

**Why intuition fails.** Count people instead of probabilities. In
10,000 people: 100 are sick, of whom 99 test positive. 9,900 are
healthy, of whom 5% — 495 people — false-alarm. So among
99 + 495 = 594 positive tests, only 99 are real: 99/594 = 1/6. The
false positives swamp the true ones because they are drawn from a
much larger pool. The **base rate** (prior prevalence) dominates
whenever the condition is rare.

**The simulation** (`simulate_posterior`) does exactly this counting
with 2,000,000 simulated people. Note the standard error uses the
number of *positive tests* (~119,000) as the effective sample size,
not the 2,000,000 people — only positives enter the estimate.

**Interview reflex:** whenever you hear "the test is X% accurate,"
ask "accurate in which direction, and what's the base rate?"
$P(+ \mid D)$ and $P(D \mid +)$ are different numbers, and confusing
them is the base-rate fallacy. The same structure appears in
trading: a signal that is right 60% of the time *when it fires* is
useless if it fires mostly on noise.

---

## 3. Pattern waiting times: why HH ≠ HT

**The question.** Flip a fair coin until you see HH; how many flips
on average? Until HT? Both patterns have probability 1/4 in any
given pair of flips, so the naive answer is 4 for both. The truth:
$E[HH] = 6$, $E[HT] = 4$.

**State equations.** Track the longest suffix of your flips so far
that is a prefix of the pattern — that is your "progress." For HH:

- State 0: no pending H. State 1: last flip was H.
- $E_0 = 1 + \tfrac12 E_1 + \tfrac12 E_0$ (H advances, T stays)
- $E_1 = 1 + \tfrac12 \cdot 0 + \tfrac12 E_0$ (H finishes; **T sends
  you back to state 0**)

Solving: $E_0 = 2 + E_1$, $E_1 = 1 + E_0/2$, so $E_0 = 6$.

For HT, only the second equation changes: from state 1, another H
*keeps* you in state 1 (you still have a pending H):

- $E_1 = 1 + \tfrac12 E_1 + \tfrac12 \cdot 0 \Rightarrow E_1 = 2$,
  so $E_0 = 4$.

**The intuition to say out loud:** "HH has self-overlap — its prefix
H is also its suffix — so a tail after a head destroys your progress.
HT has no overlap, so progress is never destroyed. Overlapping
patterns clump together and leave longer gaps, which raises the
mean wait."

**General formula (autocorrelation).** For any pattern,

$$E[\text{wait}] = \sum_{k \in \text{borders}} \frac{1}{P(\text{first } k \text{ symbols})},$$

where a *border* is a length $k$ whose prefix equals the suffix.
HH: borders H and HH → $2 + 4 = 6$. HT: only itself → $4$. HTH:
borders H and HTH → $2 + 8 = 10$. HHH: $2 + 4 + 8 = 14$. The code
implements this directly (`expected_waiting_time`).

*Where it comes from (sketch):* imagine a gambler arriving each flip
and betting $1 that the pattern starts now, doubling down on
subsequent symbols at fair odds. When the pattern completes, the
gamblers whose bets align with borders get paid. The total payout is
exactly the sum above, and fairness (martingale) forces
$E[\text{wait}] = E[\text{payout}]$. This is the classic
"pattern-matching martingale" — worth knowing exists; the
state-equation derivation is the one to reproduce live.

**Simulation note:** the code generates a matrix of flips and finds
the first match with sliding-window boolean logic — worth being able
to explain, since "how would you simulate this efficiently?" is a
fair follow-up. The waiting-time distribution is right-skewed
(geometric-like tail), which is why the mean exceeds the median —
see `figures/pattern_waiting_hist.png`.

---

## 4. Gambler's ruin

**The question.** Start with $3, bet $1 per flip (win prob $p$),
stop at $5 or $0. Probability of reaching $5? Expected number of
flips?

**First-step derivation.** Let $f(i)$ = win probability from fortune
$i$. Boundaries: $f(0) = 0$, $f(N) = 1$ (here $N = 5$). Condition on
the first flip:

$$f(i) = p\, f(i+1) + q\, f(i-1), \qquad q = 1 - p.$$

This linear recurrence solves to

$$f(i) = \frac{1 - (q/p)^i}{1 - (q/p)^N} \quad (p \neq \tfrac12), \qquad f(i) = \frac{i}{N} \quad (p = \tfrac12).$$

Fair coin, $i = 3$, $N = 5$: $f = 3/5 = 0.6$. Biased coin
$p = 0.55$: $q/p = 9/11$, so
$f = (1 - (9/11)^3)/(1 - (9/11)^5) \approx 0.714$. A 5-percentage-point
edge in the coin buys 11 points of win probability — edges compound
over repeated bets.

**Martingale shortcut (fair coin).** Your fortune is a martingale
and the game ends at 0 or $N$, so
$E[\text{final}] = i = N \cdot f(i) + 0 \cdot (1 - f(i))$, giving
$f(i) = i/N$ immediately. For the biased coin, $(q/p)^{\text{fortune}}$
is the martingale, and the same argument produces the biased
formula. If you remember one derivation for interviews, remember
this one: it takes 20 seconds.

**Expected duration.** With $g(i)$ = expected remaining flips,
$g(i) = 1 + p\,g(i+1) + q\,g(i-1)$, $g(0) = g(N) = 0$. Fair coin:
$g(i) = i(N-i)$ — here $3 \times 2 = 6$ flips. Biased:
$g(i) = \big(i - N f(i)\big)/(q - p) \approx 5.71$ at $p = 0.55$
(drift toward the target ends the game sooner).

**Simulation note:** all walks advance in lockstep; absorbed walks
are masked out each step. The win-rate standard error is the
binomial $\sqrt{\hat{p}(1-\hat{p})/n}$.

**Why quants care:** ruin probabilities are the mathematics of
bankroll survival — position sizing, drawdown limits, and "how much
edge do I need to survive variance" all reduce to this random walk.

---

## 5. Option pricing and Black-Scholes

### The contract

A European call with strike $K$ and expiry $T$ pays
$\max(S_T - K, 0)$: you profit dollar-for-dollar above the strike,
and lose nothing below it (beyond the premium you paid). Its price
today is what a fair market charges for that asymmetric payoff.

### The model

Black-Scholes assumes the stock follows **geometric Brownian
motion**: log-returns are normal. Under the risk-neutral measure
(see below), the terminal price is

$$S_T = S_0 \exp\!\big((r - \tfrac12\sigma^2)T + \sigma\sqrt{T}\, Z\big), \qquad Z \sim N(0,1),$$

where $r$ is the risk-free rate and $\sigma$ the volatility. The
$-\tfrac12\sigma^2$ term is not a fudge: it is exactly what makes
$E[S_T] = S_0 e^{rT}$, i.e. the stock earns the risk-free rate *on
average* under risk-neutral dynamics (because $E[e^{\sigma\sqrt{T}Z}]
= e^{\sigma^2 T/2}$ for normal $Z$).

### Risk-neutral pricing, in one paragraph

The price of any derivative equals its **discounted expected payoff
under risk-neutral probabilities**: $\text{price} = e^{-rT} E^Q[\text{payoff}]$.
"Risk-neutral" means we price *as if* investors only require the
risk-free return — not because they do, but because hedging lets a
market maker replicate the payoff with stock and cash, and
replication cost does not depend on anyone's risk preferences or on
the stock's true expected return. That is why the drift in the
formula is $r$ and not the stock's real-world expected return $\mu$:
$\mu$ cancels out of the hedged portfolio. (Full derivation needs
Itô calculus; the one-paragraph version above is what interviews
expect at intern level, plus knowing the drift is $r$.)

### The closed form

$$C = S_0 \Phi(d_1) - K e^{-rT} \Phi(d_2), \quad d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}.$$

Reading it: $\Phi(d_2)$ is the risk-neutral probability of finishing
in the money, so $K e^{-rT}\Phi(d_2)$ is the discounted expected
strike you pay. $S_0 \Phi(d_1)$ is the expected stock value you
receive in those same states (weighted toward high outcomes, hence
$d_1 > d_2$). For $S_0 = K = 100$, $r = 5\%$, $\sigma = 20\%$,
$T = 1$: $d_1 = 0.35$, $d_2 = 0.15$, $C \approx 10.4506$.

Qualitative facts to have ready: the call price increases with spot
(delta > 0), increases with volatility (vega > 0 — asymmetry means
volatility helps the holder), decreases with strike, and tends to
$\max(S_0 - K, 0)$ as $T \to 0$. The tests assert all of these.

### Monte Carlo and convergence

Simulate $S_T$ many times, average the payoffs, discount. The error
is $\sigma_{\text{payoff}}/\sqrt{N}$: at $N = 10^6$ paths the
standard error here is about \$0.015 on a \$10.45 option. The
convergence study (and `figures/black_scholes_convergence.png`)
shows the absolute error tracking the $2 \times \text{SE}$ line with
log-log slope $\approx -1/2$ (fitted −0.49). Practical consequence:
each extra digit of accuracy costs 100× the paths. That is why
variance reduction matters.

**Antithetic variates** (implemented): pair each draw $Z$ with $-Z$.
The call payoff increases with $Z$, so paired payoffs are negatively
correlated and their average is less variable than two independent
draws. Here it cuts the standard error from 0.0147 to 0.0104 at the
same path count — about 2× effective paths for free. The standard
error must be computed from the *pair averages*, since pairs are not
independent of each other.

**When Monte Carlo beats formulas:** path-dependent payoffs (Asian,
barrier, lookback options), multiple underlyings, stochastic
volatility — anywhere the expectation has no closed form. The
workflow is always: validate the simulator where a formula exists
(this repo), then trust it where none does.

---

## 6. Interview questions with model answers

**Q1. A fair coin is flipped until HH appears. Expected flips? Until
HT?**
HH: 6; HT: 4. Set up state equations on "last flip was H or not."
For HH a tail after a head resets progress; for HT it doesn't.
Self-overlap is the whole story. (Section 3.)

**Q2. You start with $3, bet $1 on a fair coin, stop at $5 or $0.
Probability you reach $5? Expected flips?**
$3/5 = 0.6$; expected duration $3 \times 2 = 6$. One-line proof:
fortune is a martingale, so $E[\text{final}] = 3 = 5p$. (Section 4.)

**Q3. Same setup, but the coin wins with probability 0.55.**
$(1 - (9/11)^3)/(1 - (9/11)^5) \approx 0.714$. The martingale is now
$(q/p)^{\text{fortune}}$.

**Q4. A disease affects 1% of people. A test is 99% sensitive with
a 5% false-positive rate. You test positive — probability you're
sick?**
$1/6 \approx 16.7\%$. Count: per 10,000 people, 99 true positives
vs 495 false positives. Base rates dominate. (Section 2.)

**Q5. Your Monte Carlo pricer uses 10,000 paths and has error about
0.10. How many paths for error 0.01?**
Error scales as $1/\sqrt{N}$, so 100× the paths: 1,000,000. (Or use
variance reduction — antithetic variates, control variates — to get
the same accuracy cheaper.)

**Q6. Why does the Black-Scholes drift use the risk-free rate
instead of the stock's expected return?**
Because the option can be replicated by dynamically hedging with
stock and cash; the replication cost is independent of the stock's
real-world drift, so pricing proceeds under risk-neutral
probabilities where everything earns $r$ on average. (Section 5.)

**Q7. What are $d_1$ and $d_2$ intuitively?**
$\Phi(d_2)$ is the risk-neutral probability of finishing in the
money. $\Phi(d_1)$ is a delta-like weight: the expected stock value
received conditional on exercise, as a fraction of spot. $d_1 - d_2
= \sigma\sqrt{T}$.

**Q8. Expected flips to get the first head with a coin biased to
$p$? To get HHH with a fair coin?**
$1/p$ (geometric). HHH: borders H, HH, HHH give $2 + 4 + 8 = 14$ —
much longer than the naive $2^3 = 8$ because of overlap.

**Q9. How do you test a Monte Carlo simulation?**
Benchmark against cases with known answers; check the estimate lands
within a few standard errors; verify the error shrinks like
$1/\sqrt{N}$; use fixed seeds for reproducibility; sanity-check
limits and monotonicity. Exactly what this repo's test suite does.

**Q10. What is a martingale, and where did you use one?**
A process with $E[X_{t+1} \mid \text{history}] = X_t$ — a fair game.
Used it for gambler's ruin (fortune, or $(q/p)^{\text{fortune}}$ when
biased) and implicitly in the pattern-waiting formula. Optional
stopping: a stopped fair game is still fair, which converts
probabilities into equations.

**Q11. A game pays the face value of a die roll. Fair price? You
pay $3 — expected profit over 100 plays?**
$E[\text{face}] = 3.5$, so \$3.50. At \$3 you make \$0.50/play in
expectation, \$50 over 100 plays (linearity of expectation; the
*standard deviation* over 100 plays is what makes any single run
differ).

**Q12. Two dice: probability of sum 7? Why is 7 the most likely
sum?**
$6/36 = 1/6$. Seven has the most decompositions (1+6, …, 6+1). Same
counting logic underlies the birthday problem: 23 people make
$\binom{23}{2} = 253$ pairs, each a chance to collide, hence
$\approx 50.7\%$.

---

## 7. Extensions to try next

Each of these is a small step from the current code and a plausible
interview follow-up:

1. **Control variates** for the call pricer: use $S_T$ itself (whose
   risk-neutral expectation $S_0 e^{rT}$ is known) to cancel part of
   the payoff's variance. Compare standard errors with antithetic.
2. **Put-call parity check:** implement the put pricer and verify
   $C - P = S_0 - K e^{-rT}$ in simulation.
3. **Asian option:** payoff on the average price along the path —
   no closed form, so Monte Carlo is the only route; validate
   against the European pricer in the limit of one averaging date.
4. **Pattern waiting with a Markov chain:** build the transition
   matrix for a pattern's states and solve $(I - Q)^{-1}\mathbf{1}$
   for expected waiting times — connects directly to spectral
   methods (eigenvalues of transition matrices) from dynamical
   systems.
5. **Ruin with unequal bets:** bet $2 instead of $1, or bet a fixed
   fraction of bankroll (Kelly-style) and compare ruin probabilities.
6. **Poisson arrivals:** simulate call arrivals at rate $\lambda$
   and verify $P(\text{no call in } t) = e^{-\lambda t}$ — the
   continuous-time cousin of the geometric distribution.
