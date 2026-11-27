# 제11장 베이지안 추론 *(Bayesian Inference)*

## 사전분포와 사후분포 *(Prior and Posterior Distributions)*

추정량을 비교할 때의 베이지안평균제곱오차 또는 검정법을 비교할 때의 베이지안평균오류확률이라는 비교 기준에서와 같이 베이지안 추론에서는 모수 $\theta\in\Omega$에 관한 사전분포(事前分布, prior distribution)가 있는 것을 전제로 하여 추론의 효율성을 평가한다. 흔히 이러한 사전분포는 모수 $\theta\in\Omega$에 관한 확률밀도함수 $\pi(\theta)$로 나타내어지고, 이는 자료를 관측하기 전의 정보가 수량화된 것으로 해석한다. 이와 같은 사전분포의 존재성과 유일성은 논란의 여지가 많고 이에 따른 베이지안 추론에 대한 논쟁의 시초가 되기도 한다.

이제부터는 사전 정보가 사전확률밀도함수(事前確率密度函數, prior probability density function) $\pi(\theta)$로 주어진 것을 전제로 하여 베이지안 추론을 소개하도록 한다. 다음의 베이즈 정리는 베이지안 추론의 근본을 제공하는 정리이다.

> 각주 사전확률밀도함수: 사전분포가 확률분포가 아닌 경우도 고려하여 베이지안 추론을 하기도 한다. 이러한 경우의 사전분포를 불완전사전분포(不完全事前分布, improper prior distribution)라고 한다.

### 정리 11.1.1 베이즈 정리

확률밀도함수가 $f(x|\theta)$, $\theta\in\Omega$인 모집단에서의 랜덤표본이 $X_1,\cdots,X_n$이고 모수 $\theta\in\Omega$에 관한 사전확률밀도함수가 $\pi(\theta)$이면, $\mathbf{X}=(X_1,\cdots,X_n)^t=\mathbf{x}$가 주어진 조건에서 $\theta$의 확률밀도함수는 다음과 같은 $\theta$에 관한 비례식에 의하여 정해진다.

$$
\pi(\theta|\mathbf{x})\propto L(\theta;\mathbf{x})\pi(\theta),\quad \theta\in\Omega
$$

$$
L(\theta;\mathbf{x})=pdf(\mathbf{x}|\theta)=\prod_{i=1}^{n}f(x_i|\theta)
$$

> 각주: 이 정리는 <정리 1.2.2>를 확률밀도함수의 경우로 나타낸 것이며, 이 장에서는 조건부 확률밀도함수인 것을 강조하는 뜻에서 모형의 확률밀도함수를 $f(x;\theta)$ 대신 $f(x|\theta)$로 나타내고, 확률변수 $\Theta$와 취하는 값 $\theta$를 구별하지 않고 모두 $\theta$로 나타내기로 한다.

- 정리 11.1.1이 성립하기 위해서는 주변확률밀도함수가 $0<pdf_{\mathbf{X}}(\mathbf{x})<\infty$를 만족하여야 한다. 불완전사전분포를 사용하는 경우에는 특히 사후분포의 정규화 가능성을 확인하여야 한다.

#### 증명

조건부 확률밀도함수의 정의에 따라

$$
\pi(\theta|\mathbf{x})
=\frac{pdf(\mathbf{x},\theta)}{pdf_{\mathbf{X}}(\mathbf{x})}
=\frac{pdf(\mathbf{x}|\theta)\pi(\theta)}{pdf_{\mathbf{X}}(\mathbf{x})}
$$

이고, 비례상수를 정해주는 $\mathbf{X}$의 주변확률밀도함수가

$$
pdf_{\mathbf{X}}(\mathbf{x})=
\begin{cases}
\displaystyle\int_{\Omega}pdf(\mathbf{x}|\theta)\pi(\theta)d\theta
& \text{(연속형 경우)}\\[8pt]
\displaystyle\sum_{\theta\in\Omega}pdf(\mathbf{x}|\theta)\pi(\theta)
& \text{(이산형 경우)}
\end{cases}
$$

와 같이 비례식의 합으로 결정되는 것을 알 수 있다.

<정리 11.1.1>에서의 조건부 확률밀도함수 $\pi(\theta|\mathbf{x})$를 사후확률밀도함수(事後確率密度函數, posterior probability density function)라고 하며 <정리 11.1.1>을 간략하게

$$
posterior\propto likelihood\times prior
$$

와 같이 나타내기도 한다.

#### 예 11.1.1 이항 가능도와 베타 사전분포

베르누이 모집단 $\operatorname{Bernoulli}(\theta)$, $0\leq\theta\leq1$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라고 할 때, $\theta$의 사전분포가 $\operatorname{Beta}(\alpha,\beta)$, $\alpha>0$, $\beta>0$이면

$$
\begin{aligned}
\pi(\theta|\mathbf{x})
&\propto L(\theta;\mathbf{x})\pi(\theta)\\
&\propto\theta^t(1-\theta)^{n-t}
\theta^{\alpha-1}(1-\theta)^{\beta-1}I_{(0,1)}(\theta),
\quad t=\sum_{i=1}^{n}x_i
\end{aligned}
$$

$$
\therefore\quad
\pi(\theta|\mathbf{x})\propto
\theta^{t+\alpha-1}(1-\theta)^{n-t+\beta-1}I_{(0,1)}(\theta)
$$

따라서 $\theta$의 사후분포는 $\operatorname{Beta}(t+\alpha,n-t+\beta)$ $\left(t=\sum_{i=1}^{n}x_i\right)$임을 알 수 있다. 즉

$$
\pi(\theta|\mathbf{x})=
\frac{\Gamma(n+\alpha+\beta)}
{\Gamma(t+\alpha)\Gamma(n-t+\beta)}
\theta^{t+\alpha-1}(1-\theta)^{n-t+\beta-1}
I_{(0,1)}(\theta)
$$

#### 예 11.1.2 포아송 가능도와 감마 사전분포

포아송 모집단 $\operatorname{Poisson}(\theta)$, $\theta\geq0$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라고 할 때, $\theta$의 사전분포가 $\operatorname{Gamma}(\alpha,\beta)$, $\alpha>0$, $\beta>0$이면

$$
\begin{aligned}
\pi(\theta|\mathbf{x})
&\propto L(\theta;\mathbf{x})\pi(\theta)\\
&\propto e^{-n\theta}\theta^t\theta^{\alpha-1}
e^{-\theta/\beta}I_{[0,+\infty)}(\theta),
\quad t=\sum_{i=1}^{n}x_i
\end{aligned}
$$

$$
\therefore\quad
\pi(\theta|\mathbf{x})\propto
\theta^{t+\alpha-1}e^{-(n+\beta^{-1})\theta}
I_{[0,+\infty)}(\theta)
$$

따라서 $\theta$의 사후분포는 $\operatorname{Gamma}(t+\alpha,(n+\beta^{-1})^{-1})$ $\left(t=\sum_{i=1}^{n}x_i\right)$임을 알 수 있다. 즉

$$
\pi(\theta|\mathbf{x})=
\frac{1}{\Gamma(t+\alpha)(n+\beta^{-1})^{-t-\alpha}}
\theta^{t+\alpha-1}
e^{-\theta/(n+\beta^{-1})^{-1}}
I_{[0,+\infty)}(\theta)
$$

#### 예 11.1.3 지수분포 가능도와 감마 사전분포

지수분포 모집단 $\operatorname{Exp}(\theta)$, $\theta>0$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라고 할 때, $\lambda=1/\theta$의 사전분포가 $\operatorname{Gamma}(\alpha,\beta)$, $\alpha>0$, $\beta>0$이면

$$
\begin{aligned}
\pi(\lambda|\mathbf{x})
&\propto L(\lambda;\mathbf{x})\pi(\lambda)\\
&\propto\lambda^ne^{-\lambda t}
\lambda^{\alpha-1}e^{-\lambda/\beta}
I_{(0,+\infty)}(\lambda),
\quad t=\sum_{i=1}^{n}x_i
\end{aligned}
$$

$$
\therefore\quad
\pi(\lambda|\mathbf{x})\propto
\lambda^{n+\alpha-1}e^{-(t+\beta^{-1})\lambda}
I_{(0,+\infty)}(\lambda)
$$

따라서 $\lambda=1/\theta$의 사후분포는 $\operatorname{Gamma}(n+\alpha,(t+\beta^{-1})^{-1})$ $\left(t=\sum_{i=1}^{n}x_i\right)$임을 알 수 있다. 즉

$$
\pi(\lambda|\mathbf{x})=
\frac{1}{\Gamma(n+\alpha)(t+\beta^{-1})^{-n-\alpha}}
\lambda^{n+\alpha-1}
e^{-\lambda/(t+\beta^{-1})^{-1}}
I_{(0,+\infty)}(\lambda)
$$

이러한 사후분포를 $\theta$를 사용하여 나타내면

$$
\left.\frac{t+\beta^{-1}}{\theta}\right|_{\mathbf{X}=\mathbf{x}}
\sim\operatorname{Gamma}(n+\alpha,1),
\quad t=\sum_{i=1}^{n}x_i
$$

또는 $\theta$의 사후확률밀도함수는

$$
\pi(\theta|\mathbf{x})
=\pi(\lambda|\mathbf{x})
\left|\frac{d\lambda}{d\theta}\right|,
\quad \lambda=1/\theta
$$

$$
\therefore\quad
\pi(\theta|\mathbf{x})=
\frac{1}{\Gamma(n+\alpha)(t+\beta^{-1})^{-n-\alpha}}
\theta^{-n-\alpha+1}e^{-(t+\beta^{-1})/\theta}
\theta^{-2}I_{(0,+\infty)}(\theta)
$$

#### 예 11.1.4 정규분포 가능도와 정규 사전분포(분산을 아는 경우)

정규분포 모집단 $\operatorname{N}(\theta,\sigma^2)$, $-\infty<\theta<+\infty$에서 분산 $\sigma^2$을 알고 있는 경우에 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라고 할 때, $\theta$의 사전분포가 $\operatorname{N}(\mu_0,\sigma_0^2)$이면

$$
\begin{aligned}
\pi(\theta|\mathbf{x})
&\propto L(\theta;\mathbf{x})\pi(\theta)\\
&\propto\exp\left\{
-\frac{1}{2\sigma^2}\sum_{i=1}^{n}(x_i-\theta)^2
\right\}
\exp\left\{
-\frac{1}{2\sigma_0^2}(\theta-\mu_0)^2
\right\}
\end{aligned}
$$

따라서

$$
\pi(\theta|\mathbf{x})\propto
\exp\left\{
-\frac{n}{2\sigma^2}(\theta-\bar{x})^2
-\frac{1}{2\sigma_0^2}(\theta-\mu_0)^2
\right\}
$$

이제

$$
\mu(\mathbf{x})=
(n\sigma^{-2}\bar{x}+\sigma_0^{-2}\mu_0)/
(n\sigma^{-2}+\sigma_0^{-2}),\quad
\sigma^2(\mathbf{x})=(n\sigma^{-2}+\sigma_0^{-2})^{-1}
$$

라고 하면

$$
\pi(\theta|\mathbf{x})\propto
\exp\left\{
-\frac{(\theta-\mu(\mathbf{x}))^2}{2\sigma^2(\mathbf{x})}
\right\}
$$

$$
\therefore\quad
\pi(\theta|\mathbf{x})=
(2\pi\sigma^2(\mathbf{x}))^{-1/2}
\exp\left\{
-\frac{(\theta-\mu(\mathbf{x}))^2}{2\sigma^2(\mathbf{x})}
\right\}
$$

즉

$$
\theta|_{\mathbf{X}=\mathbf{x}}
\sim\operatorname{N}(\mu(\mathbf{x}),\sigma^2(\mathbf{x}))
$$


이제까지의 예에서 공통점은 사전분포와 사후분포의 함수 형태가 같다는 것이다. 이와 같이 사후분포가 사전분포와 같은 함수 형태로 주어지는 경우의 사전분포를 켤레 사전분포(conjugate prior distribution)라고 부른다.

### 정리 11.1.2 정규분포 가능도와 켤레 사전분포

정규분포 모집단 $\operatorname{N}(\mu,\sigma^2)$, $-\infty<\mu<+\infty$, $\sigma^2>0$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라 하고 $\boldsymbol{\theta}=(\mu,\sigma^2)^t$의 사전분포가

$$
\begin{cases}
(\sigma^2\text{이 주어진 조건에서 }\mu\text{의 조건부분포})\\
\qquad \mu|_{\sigma^2}\sim\operatorname{N}(\mu_0,\sigma^2/\kappa_0)\\[6pt]
(\sigma^2\text{의 역수의 분포})\\
\qquad \nu_0\sigma_0^2/\sigma^2\sim\chi^2(\nu_0)
\end{cases}
$$

라고 할 때,

$$
\kappa_n=n+\kappa_0,\quad
\nu_n=n+\nu_0,\quad
s^2=\sum_{i=1}^{n}(x_i-\bar{x})^2/(n-1)
$$

$$
\mu_n(\mathbf{x})=(n+\kappa_0)^{-1}(n\bar{x}+\kappa_0\mu_0),
$$

$$
\nu_n\sigma_n^2(\mathbf{x})=
\nu_0\sigma_0^2+(n-1)s^2+
(\kappa_0^{-1}+n^{-1})^{-1}(\bar{x}-\mu_0)^2
$$

이라고 하면 $\boldsymbol{\theta}=(\mu,\sigma^2)^t$의 사후분포에 대하여 다음이 성립한다.

(a) (결합 사후분포)

$$
\begin{cases}
(\mathbf{X}=\mathbf{x}\text{와 }\sigma^2\text{이 주어진 조건에서 }\mu\text{의 조건부분포})\\
\qquad \mu|_{\sigma^2,\mathbf{x}}
\sim\operatorname{N}(\mu_n(\mathbf{x}),\sigma^2/\kappa_n)\\[6pt]
(\mathbf{X}=\mathbf{x}\text{가 주어진 조건에서 }\sigma^2\text{의 역수의 분포})\\
\qquad \displaystyle
\left.\frac{\nu_n\sigma_n^2(\mathbf{x})}{\sigma^2}\right|_{\mathbf{x}}
\sim\chi^2(\nu_n)
\end{cases}
$$

(b) ($\mu$의 주변 사후분포) ($\mathbf{X}=\mathbf{x}$가 주어진 조건에서 $\mu$의 분포)

$$
\left.
\frac{\mu-\mu_n(\mathbf{x})}{\sigma_n(\mathbf{x})/\sqrt{\kappa_n}}
\right|_{\mathbf{x}}
\sim t(\nu_n)
$$

- 정리 11.1.2에서는 $\kappa_0>0$, $\nu_0>0$, $\sigma_0^2>0$ 및 $n\geq2$라는 조건이 필요하다.
- 정리 11.1.2의 증명 (b)에서 사용한 조건부 독립성은 표준화된 확률변수의 조건부분포가 $\sigma^2$에 의존하지 않는다는 사실로부터 성립한다.

#### 증명

사전분포와 사후분포가 모두 $\sigma^2$의 역수인 $1/\sigma^2$을 사용하여 표현되었으므로, 이를 강조하기 위하여 $\pi(\mu|\sigma^2)d\mu\pi(\sigma^{-2})d\sigma^{-2}$과 같이 미분 기호도 포함하여 나타내기로 한다.

(a) 베이즈 정리에 따라 다음 비례식으로부터 사후분포를 구할 수 있다.

$$
\pi(\mu,\sigma^{-2}|\mathbf{x})d\mu d\sigma^{-2}
\propto
L(\mu,\sigma^2;\mathbf{x})
\pi(\mu|\sigma^2)d\mu
\pi(\sigma^{-2})d\sigma^{-2}
$$

한편 가능도와 사전분포로부터 이 비례식을 계산하면 다음과 같다.

$$
L(\mu,\sigma^2;\mathbf{x})\propto
(\sigma^2)^{-n/2}
\exp\left\{
-\frac{(n-1)s^2+n(\mu-\bar{x})^2}{2\sigma^2}
\right\}
$$

$$
\pi(\mu|\sigma^2)d\mu
\propto
(\sigma^2/\kappa_0)^{-1/2}
\exp\left\{
-\frac{(\mu-\mu_0)^2}{2\sigma^2/\kappa_0}
\right\}d\mu
$$

$$
\pi(\sigma^{-2})d\sigma^{-2}
\propto
(\sigma^{-2})^{\nu_0/2-1}
\exp\left(
-\frac{1}{2}\frac{\nu_0\sigma_0^2}{\sigma^2}
\right)d\sigma^{-2}
$$

$$
\begin{aligned}
n(\mu-\bar{x})^2+\kappa_0(\mu-\mu_0)^2
&=(n+\kappa_0)(\mu-\mu_n(\mathbf{x}))^2\\
&\quad+n\kappa_0(\bar{x}-\mu_0)^2/(n+\kappa_0)
\end{aligned}
$$

따라서

$$
\kappa_n=n+\kappa_0,\quad
\mu_n(\mathbf{x})=(n+\kappa_0)^{-1}(n\bar{x}+\kappa_0\mu_0),
$$

$$
\nu_n=n+\nu_0,\quad
\nu_n\sigma_n^2(\mathbf{x})=
\nu_0\sigma_0^2+(n-1)s^2+
(\kappa_0^{-1}+n^{-1})^{-1}(\bar{x}-\mu_0)^2
$$

라고 하면 다음과 같은 비례식을 얻게 되어 (a)의 사후분포가 성립하는 것을 알 수 있다.

$$
\begin{cases}
\displaystyle
\pi(\mu|\sigma^2,\mathbf{x})d\mu
\propto
(\sigma^2/\kappa_n)^{-1/2}
\exp\left\{
-\frac{(\mu-\mu_n(\mathbf{x}))^2}{2\sigma^2/\kappa_n}
\right\}d\mu\\[12pt]
\displaystyle
\pi(\sigma^{-2}|\mathbf{x})d\sigma^{-2}
\propto
(\sigma^{-2})^{\nu_n/2-1}
\exp\left\{
-\frac{1}{2}\frac{\nu_n\sigma_n^2(\mathbf{x})}{\sigma^2}
\right\}d\sigma^{-2}
\end{cases}
$$

(b) (a)로부터

$$
\left.
\frac{\mu-\mu_n(\mathbf{x})}{\sigma/\sqrt{\kappa_n}}
\right|_{\sigma^2,\mathbf{x}}
\sim\operatorname{N}(0,1)
$$

임을 알 수 있다. 따라서, $\mathbf{X}=\mathbf{x}$인 조건에서 $\dfrac{\mu-\mu_n(\mathbf{x})}{\sigma/\sqrt{\kappa_n}}$와 $\dfrac{\nu_n\sigma_n^2(\mathbf{x})}{\sigma^2}$은 서로 독립이고

$$
\left.
\frac{\mu-\mu_n(\mathbf{x})}{\sigma/\sqrt{\kappa_n}}
\right|_{\mathbf{x}}
\sim\operatorname{N}(0,1),
\quad
\left.
\frac{\nu_n\sigma_n^2(\mathbf{x})}{\sigma^2}
\right|_{\mathbf{x}}
\sim\chi^2(\nu_n)
$$

이고, $t$분포의 대의적 정의로부터

$$
\left.
\frac{\mu-\mu_n(\mathbf{x})}
{\sigma_n(\mathbf{x})/\sqrt{\kappa_n}}
=
\frac{
\displaystyle\frac{\mu-\mu_n(\mathbf{x})}{\sigma/\sqrt{\kappa_n}}
}{
\displaystyle\sqrt{\frac{\nu_n\sigma_n^2(\mathbf{x})}{\sigma^2}/\nu_n}
}
\right|_{\mathbf{x}}
\sim t(\nu_n)
$$

이제까지의 예나 정리에서 주어진 켤레 사전분포가 아닌 사전분포의 경우에는 흔히 사후분포의 계산이 어려운 경우가 많이 있다. 특히 베이즈 정리에서 비례상수로 간주되는 랜덤표본의 주변분포를 계산하는 것이 매우 어려운 경우가 많이 있다. 이러한 경우에는 마르코프연쇄 모의실험(Markov chain Monte Carlo)을 이용하여 사후분포를 구하는 방법이 개발되어 있다.

> 각주: 이에 대한 상세한 논의는 참고서적[Robert and Casella, 1999]에 주어져 있다.

이러한 계산적 측면보다는 사전 정보를 잘 반영하도록 사전분포를 정하는 것이 중요하지만, 켤레 사전분포를 전제하면 사후분포에 대한 이론 전개가 용이하므로 이 책에서는 켤레 사전분포를 가정한 베이즈 추론을 소개하기로 한다.

## 베이지안 추론 *(Bayesian Inference)*

베이지안 추론에서는 사후분포를 근본으로 하여 추론의 목적에 부합하도록 사후분포를 요약하여 사용하게 된다. 예를 들어 베이지안 관점에서의 추정값으로는 사후분포의 대표값인 사후평균(事後平均, posterior mean), 사후중앙값(事後中央値, posterior median), 사후최빈값(事後最頻値, posterior mode) 등을 사용하고, 추정의 정밀도는 사후분포의 분산 또는 분위수 등으로 나타낸다.

#### 예 11.2.1 정규분포 가능도와 정규 사전분포(분산을 아는 경우) 모형에서 베이지안 추정

정규분포 모집단 $\operatorname{N}(\theta,\sigma^2)$, $-\infty<\theta<+\infty$에서 분산 $\sigma^2$을 알고 있는 경우에 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라고 할 때, $\theta$의 사전분포가 $\operatorname{N}(\mu_0,\sigma_0^2)$이면 사후분포가

$$
\theta|_{\mathbf{X}=\mathbf{x}}
\sim\operatorname{N}(\mu(\mathbf{x}),\sigma^2(\mathbf{x}))
$$

$$
\mu(\mathbf{x})=
(n\sigma^{-2}\bar{x}+\sigma_0^{-2}\mu_0)/
(n\sigma^{-2}+\sigma_0^{-2}),
\quad
\sigma^2(\mathbf{x})=(n\sigma^{-2}+\sigma_0^{-2})^{-1}
$$

로 주어지는 것을 <예 11.1.4>로부터 알고 있다. 따라서 이 경우에는 사후분포의 평균, 중앙값, 최빈값이 모두 일치하고, 베이지안 관점에서의 추정값으로는

$$
\hat{\theta}=
(n\sigma^{-2}\bar{x}+\sigma_0^{-2}\mu_0)/
(n\sigma^{-2}+\sigma_0^{-2})
$$

을 생각할 수 있다. 이 추정값은 사전분포의 평균 $\mu_0$와 표본평균 $\bar{x}$의 가중평균으로서 가중치가 사전분포의 정밀도를 나타내는 $\sigma_0^{-2}$와 표본의 정밀도를 나타내는 $n\sigma^{-2}$로 주어지는 것을 알 수 있다. 또한, 이 경우에 사후분포로부터

$$
\operatorname{P}\left\{
|\theta-\hat{\theta}|\leq z_{\alpha/2}\sigma(\mathbf{x})
\mid\mathbf{X}=\mathbf{x}
\right\}=1-\alpha
$$

와 같은 사후확률을 얻게 되고, 이로부터 모평균 $\theta$에 관한 구간

$$
\hat{\theta}-z_{\alpha/2}\sigma(\mathbf{x})
\leq\theta\leq
\hat{\theta}+z_{\alpha/2}\sigma(\mathbf{x})
$$

을 신뢰수준(信賴水準, credible level) $1-\alpha$의 베이지안 신뢰구간(credible interval)이라고 부른다. 이와 같은 베이지안 신뢰구간에서는 신뢰수준이 사후확률로 해석될 수 있는 점이 사전분포의 존재를 가정하지 않는 입장에서의 신뢰구간에 대한 해석과 그 의미가 다르다는 점에 유의하여야 한다.

#### 예 11.2.2 정규분포 가능도와 켤레 사전분포 모형에서 베이지안 추정

정규분포 모집단 $\operatorname{N}(\mu,\sigma^2)$, $-\infty<\mu<+\infty$, $\sigma^2>0$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라 하고 $\boldsymbol{\theta}=(\mu,\sigma^2)^t$의 사전분포가

$$
\begin{cases}
(\sigma^2\text{이 주어진 조건에서 }\mu\text{의 조건부분포})\quad
\mu|_{\sigma^2}\sim\operatorname{N}(\mu_0,\sigma^2/\kappa_0)\\
(\sigma^2\text{의 역수의 분포})\quad
\nu_0\sigma_0^2/\sigma^2\sim\chi^2(\nu_0)
\end{cases}
$$

인 경우에 <정리 11.1.2>로부터 $\mu$의 주변 사후분포가 다음과 같이 주어지는 것을 알고 있다.

$$
\left.
\frac{\mu-\mu_n(\mathbf{x})}
{\sigma_n(\mathbf{x})/\sqrt{\kappa_n}}
\right|_{\mathbf{x}}
\sim t(\nu_n)
$$

$$
\kappa_n=n+\kappa_0,\quad
\mu_n(\mathbf{x})=(n+\kappa_0)^{-1}(n\bar{x}+\kappa_0\mu_0),
$$

$$
\nu_n=n+\nu_0,\quad
\nu_n\sigma_n^2(\mathbf{x})
=\nu_0\sigma_0^2+(n-1)s^2
+(\kappa_0^{-1}+n^{-1})^{-1}(\bar{x}-\mu_0)^2
$$

이 경우에도 $\nu_n=n+\nu_0>1$이므로 사후분포인 $t$분포의 평균이 존재하고, 이는 중앙값, 최빈값과 일치한다. 따라서 베이지안 관점에서의 추정값으로는

$$
\hat{\mu}=\mu_n(\mathbf{x})=
(n+\kappa_0)^{-1}(n\bar{x}+\kappa_0\mu_0)
$$

을 생각할 수 있으며, 이 경우에도 이 추정값은 사전분포의 평균 $\mu_0$와 표본평균 $\bar{x}$의 가중평균으로 주어지는 것을 알 수 있다. 또한, 이 경우에 $\mu$의 사후분포로부터

$$
\operatorname{P}\left\{
|\mu-\hat{\mu}|
\leq t_{\alpha/2}(\nu_n)\sigma_n(\mathbf{x})/\sqrt{\kappa_n}
\mid\mathbf{X}=\mathbf{x}
\right\}=1-\alpha
$$

이므로 신뢰수준 $1-\alpha$의 모평균 $\mu$에 관한 베이지안 신뢰구간은 다음과 같이 주어진다.

$$
\hat{\mu}-t_{\alpha/2}(\nu_n)
\frac{\sigma_n(\mathbf{x})}{\sqrt{\kappa_n}}
\leq\mu\leq
\hat{\mu}+t_{\alpha/2}(\nu_n)
\frac{\sigma_n(\mathbf{x})}{\sqrt{\kappa_n}}
$$

한편, 모분산 $\sigma^2$의 사후분포는 <정리 11.1.2>로부터

$$
Y=\left.
\frac{\nu_n\sigma_n^2(\mathbf{x})}{\sigma^2}
\right|_{\mathbf{X}=\mathbf{x}}
\sim\chi^2(\nu_n)
$$

이므로 이를 이용하여 $\sigma^2$에 대한 베이지안 추정을 할 수 있다. 사후분포의 평균은

$$
\begin{aligned}
\widehat{\sigma^2}^{mean}
&=\operatorname{E}(\sigma^2|\mathbf{X}=\mathbf{x})\\
&=\nu_n\sigma_n^2(\mathbf{x})
\operatorname{E}(Y^{-1}|\mathbf{X}=\mathbf{x})\\
&=\frac{\nu_n}{\nu_n-2}\sigma_n^2(\mathbf{x}),
\quad \nu_n>2
\end{aligned}
$$

로 주어지고, 사후분포의 중앙값은

$$
\begin{aligned}
&\operatorname{P}\left\{
\sigma^2\leq
\frac{\nu_n}{\chi_{0.5}^2(\nu_n)}
\sigma_n^2(\mathbf{x})
\mid\mathbf{X}=\mathbf{x}
\right\}\\
&=\operatorname{P}\left\{
\nu_n\sigma_n^2(\mathbf{x})/\sigma^2
\geq\chi_{0.5}^2(\nu_n)
\mid\mathbf{X}=\mathbf{x}
\right\}=0.5
\end{aligned}
$$

로부터

$$
\widehat{\sigma^2}^{median}
=\frac{\nu_n}{\chi_{0.5}^2(\nu_n)}
\sigma_n^2(\mathbf{x})
$$

임을 알 수 있다. 또한 $\sigma^2$의 사후분포의 최빈값을 $\sigma^2$의 사후확률밀도함수로부터 구하면

$$
\widehat{\sigma^2}^{mode}
=\frac{\nu_n}{\nu_n+2}\sigma_n^2(\mathbf{x})
$$

로 주어지는 것을 알 수 있으며, 표본크기가 큰 경우에는 $\nu_n=n+\nu_0\to\infty$이므로

$$
\frac{\nu_n}{\nu_n-2}\simeq1,\quad
\frac{\nu_n}{\chi_{0.5}^2(\nu_n)}\simeq1,\quad
\frac{\nu_n}{\nu_n+2}\simeq1
$$

이고 세 추정값이 모두 $\widehat{\sigma^2}=\sigma_n^2(\mathbf{x})$에 가까워지는 것을 알 수 있다.

한편 $\sigma^2$의 사후분포로부터

$$
\operatorname{P}\left\{
\chi_{1-\alpha/2}^2(\nu_n)
\leq\nu_n\sigma_n^2(\mathbf{x})/\sigma^2
\leq\chi_{\alpha/2}^2(\nu_n)
\mid\mathbf{X}=\mathbf{x}
\right\}=1-\alpha
$$

이므로 신뢰수준 $1-\alpha$의 모분산 $\sigma^2$에 관한 베이지안 신뢰구간을

$$
\frac{\nu_n}{\chi_{\alpha/2}^2(\nu_n)}
\sigma_n^2(\mathbf{x})
\leq\sigma^2\leq
\frac{\nu_n}{\chi_{1-\alpha/2}^2(\nu_n)}
\sigma_n^2(\mathbf{x})
$$

와 같이 구할 수 있다.

많은 경우에 표본크기가 클 때에는 사후분포를 정규분포로 근사할 수 있게되어 사후평균, 중앙값이나 최빈값들이 근사적으로 같게 되고 근사 정규분포를 이용하여 근사적인 베이지안 신뢰구간을 구할 수 있다.

> 각주: 이에 대한 상세한 논의는 참고서적[Berger, 1985]에 주어져 있다.

#### 예 11.2.3 이항 가능도와 베타 사전분포 모형에서 베이지안 추정

베르누이 모집단 $\operatorname{Bernoulli}(\theta)$, $0\leq\theta\leq1$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라고 할 때, $\theta$의 사전분포가 $\operatorname{Beta}(\alpha_1,\alpha_2)$, $\alpha_1>0$, $\alpha_2>0$인 경우에 사후분포는

$$
\theta|_{\mathbf{X}=\mathbf{x}}
\sim\operatorname{Beta}(t+\alpha_1,n-t+\alpha_2),
\quad t=\sum_{i=1}^{n}x_i
$$

로 주어지는 것을 <예 11.1.1>로부터 알고 있다. 따라서 사후분포의 평균은

$$
\begin{aligned}
\hat{\theta}^{mean}
&=\operatorname{E}(\theta|\mathbf{X}=\mathbf{x})\\
&=\frac{t+\alpha_1}{n+\alpha_1+\alpha_2}\\
&=\frac{n}{n+\alpha_1+\alpha_2}\frac{t}{n}
+\frac{\alpha_1+\alpha_2}{n+\alpha_1+\alpha_2}
\frac{\alpha_1}{\alpha_1+\alpha_2}
\end{aligned}
$$

이고, 이 추정값은 사전분포의 평균 $\dfrac{\alpha_1}{\alpha_1+\alpha_2}$와 표본비율 $\dfrac{t}{n}=\dfrac{1}{n}\displaystyle\sum_{i=1}^{n}x_i$의 가중평균으로 주어지는 것을 알 수 있다. 또한, $\theta$의 사후확률밀도함수로부터 사후분포의 최빈값을 구하면

$$
\hat{\theta}^{mode}=
\frac{(t+\alpha_1-1)_+}
{(t+\alpha_1-1)_++(n-t+\alpha_2-1)_+},
\quad a_+=\max(a,0)
$$

임을 알 수 있다. 단, 위 식은 분모가 양수인 경우에 성립하며, $t+\alpha_1\leq1$이고 $n-t+\alpha_2\leq1$인 경우에는 다음과 같이 경계에서의 최빈값을 별도로 고려하여야 한다.

$$
\begin{cases}
\{0,1\},&
t+\alpha_1<1,\quad n-t+\alpha_2<1\\
0,&
t+\alpha_1<1,\quad n-t+\alpha_2=1\\
1,&
t+\alpha_1=1,\quad n-t+\alpha_2<1\\
[0,1],&
t+\alpha_1=1,\quad n-t+\alpha_2=1
\end{cases}
$$

한편, $\theta$의 사후분포인 베타분포의 상방 $p$ 분위수를 $B_p(t+\alpha_1,n-t+\alpha_2)$로 나타내면

$$
\operatorname{P}\left\{
B_{1-\alpha/2}(t+\alpha_1,n-t+\alpha_2)
\leq\theta\leq
B_{\alpha/2}(t+\alpha_1,n-t+\alpha_2)
\mid\mathbf{X}=\mathbf{x}
\right\}=1-\alpha
$$

이므로 신뢰수준 $1-\alpha$의 모비율 $\theta$에 관한 베이지안 신뢰구간은

$$
B_{1-\alpha/2}(t+\alpha_1,n-t+\alpha_2)
\leq\theta\leq
B_{\alpha/2}(t+\alpha_1,n-t+\alpha_2)
$$

로 주어진다. 여기에서 베타분포의 분위수는 베타분포와 F분포의 관계를 이용하여 F분포의 분위수로부터 다음과 같이 구할 수 있다.

$$
B_p(r_1,r_2)=
\frac{(r_1/r_2)F_p(2r_1,2r_2)}
{1+(r_1/r_2)F_p(2r_1,2r_2)}
$$

또한 표본크기가 큰 경우에는 베타분포의 정규근사를 이용하여 사후분포에 대하여

> 각주: 정규근사
>
>[^140]: 분포를 나타내는 기호와 확률변수를 같은 기호로 나타낸다면, 카이제곱분포에 대하여
>
>$$
>\sqrt{\nu}(\chi^2(\nu)/\nu-1)
>\approx\operatorname{N}(0,2),\quad\nu\to\infty
>$$
>
>이므로 서로 독립인 $\chi^2(\nu_1)$, $\chi^2(\nu_2)$에 대하여 $\nu_1\to\infty$, $\nu_2\to\infty$, $\dfrac{\nu_1}{\nu_1+\nu_2}\to\gamma$ $(0<\gamma<1)$일 때
>
>$$
>\sqrt{\nu_1+\nu_2}
>\left\{
>\begin{pmatrix}
>\chi^2(\nu_1)/\nu_1\\
>\chi^2(\nu_2)/\nu_2
>\end{pmatrix}
>-
>\begin{pmatrix}
>1\\
>1
>\end{pmatrix}
>\right\}
>\approx
>\operatorname{N}\left(
>\mathbf{0},
>\begin{pmatrix}
>2/\gamma&0\\
>0&2/(1-\gamma)
>\end{pmatrix}
>\right)
>$$
>
>한편 베타분포의 대의적 정의로부터 다음이 성립한다.
>
>$$
>\operatorname{Beta}(r_1,r_2)
>\overset{d}{=}
>\frac{\chi^2(2r_1)}
>{\chi^2(2r_1)\oplus\chi^2(2r_2)},
>\quad
>\chi^2(2r_1)\text{과 }\chi^2(2r_2)\text{는 서로 독립}
>$$
>
>따라서 $Z_i=\sqrt{\nu_1+\nu_2}(\chi^2(\nu_i)/\nu_i-1)$, $\nu_i=2r_i$ $(i=1,2)$라고 하면
>
>$$
>\operatorname{Beta}(r_1,r_2)
>\overset{d}{\approx}
>\frac{\nu_1}{\nu_1+\nu_2}
>+\frac{1}{\sqrt{\nu_1+\nu_2}}\gamma(1-\gamma)(Z_1-Z_2)
>$$
>
>$$
>\therefore\quad
>\operatorname{Beta}(r_1,r_2)
>\approx\operatorname{N}\left(
>r_1/(r_1+r_2),\gamma(1-\gamma)/(r_1+r_2)
>\right)
>$$


$$
\theta|_{\mathbf{X}=\mathbf{x}}
\approx\operatorname{N}\left(
\hat{\theta},
\hat{\theta}(1-\hat{\theta})/(n+\alpha_1+\alpha_2)
\right),
\quad\hat{\theta}=\hat{\theta}^{mean},
\quad n\to\infty
$$

와 같이 근사적으로 정규분포임을 알 수 있다. 따라서 표본크기가 큰 경우에 근사적인 베이지안 신뢰구간은 다음과 같이 주어진다.

$$
\hat{\theta}-z_{\alpha/2}
\sqrt{\frac{\hat{\theta}(1-\hat{\theta})}{n+\alpha_1+\alpha_2}}
\leq\theta
\leq\hat{\theta}+z_{\alpha/2}
\sqrt{\frac{\hat{\theta}(1-\hat{\theta})}{n+\alpha_1+\alpha_2}}
$$

베이지안 관점에서 가설

$$
H_0:\theta\in\Omega_0
\quad vs\quad
H_1:\theta\in\Omega_1
$$

을 검정할 때에는 각 가설의 사후확률 $\operatorname{P}(\theta\in\Omega_0|\mathbf{X}=\mathbf{x})$과 $\operatorname{P}(\theta\in\Omega_1|\mathbf{X}=\mathbf{x})$을 비교하여 판단하게 된다. 이를 요약하여 두 가설의 사후확률의 비인

$$
\frac{\operatorname{P}(\theta\in\Omega_0|\mathbf{X}=\mathbf{x})}
{\operatorname{P}(\theta\in\Omega_1|\mathbf{X}=\mathbf{x})}
=
\frac{\operatorname{P}(\theta\in\Omega_0|\mathbf{X}=\mathbf{x})}
{1-\operatorname{P}(\theta\in\Omega_0|\mathbf{X}=\mathbf{x})}
$$

를 검정을 위한 요약 통계량으로 제시하기도 하며 이를 가설 $H_0$의 사후승산비(事後勝算比, posterior odds ratio)라고 부른다.

#### 예 11.2.4 단순 가설의 베이지안 검정

두 단순 가설

$$
H_0:\theta=\theta_0
\quad vs\quad
H_1:\theta=\theta_1
$$

에 대한 사전확률이

$$
\pi_0=\operatorname{P}(\theta=\theta_0),\quad
\pi_1=\operatorname{P}(\theta=\theta_1)
=1-\operatorname{P}(\theta=\theta_0)
$$

라고 하면, 랜덤표본 $\mathbf{X}=(X_1,\cdots,X_n)^t=\mathbf{x}$가 주어진 조건에서 각 가설의 사후확률은 베이즈 정리로부터 다음 비례식에 의하여 정해진다.

$$
\operatorname{P}(\theta=\theta_0|\mathbf{X}=\mathbf{x})
\propto pdf(\mathbf{x}|\theta_0)\pi_0,\quad
\operatorname{P}(\theta=\theta_1|\mathbf{X}=\mathbf{x})
\propto pdf(\mathbf{x}|\theta_1)\pi_1
$$

따라서 가설 $H_0$의 사후승산비는

$$
\frac{\operatorname{P}(\theta\in\Omega_0|\mathbf{X}=\mathbf{x})}
{1-\operatorname{P}(\theta\in\Omega_0|\mathbf{X}=\mathbf{x})}
=
\frac{pdf(\mathbf{x}|\theta_0)\pi_0}
{pdf(\mathbf{x}|\theta_1)\pi_1}
$$

로 주어진다. 따라서 <정리 9.1.1>에 주어진 베이즈 검정이 이러한 사후승산비에 기초한 검정과 일치하는 것을 알 수 있다.

#### 예 11.2.5 정규분포 모형에서 단순 가설의 베이지안 검정

정규분포 $\operatorname{N}(\mu,1)$에서의 랜덤표본을 이용하여 단순 가설

$$
H_0:\mu=\mu_0
\quad vs\quad
H_1:\mu=\mu_1
$$

을 검정하는 경우에 사전확률이

$$
\pi_0=\operatorname{P}(\mu=\mu_0),\quad
\pi_1=\operatorname{P}(\mu=\mu_1)
=1-\operatorname{P}(\mu=\mu_0)
$$

라고 하면, 가설 $H_0$의 사후승산비는

$$
\frac{pdf(\mathbf{x}|\mu_0)\pi_0}
{pdf(\mathbf{x}|\mu_1)\pi_1}
=
\exp\left\{
n(\mu_0-\mu_1)
\left(\bar{x}-\frac{\mu_0+\mu_1}{2}\right)
+\log(\pi_0/\pi_1)
\right\}
$$

로 주어지고 이를 이용하여 <예 9.1.1>에서와 같이 검정을 할 수 있다. 또는 표본평균 $\bar{x}$의 변화에 따른 가설 $H_0$의 사후승산비의 변화를 그래프로 나타내어 가설 검정에 대한 정보를 요약할 수도 있다.

#### 예 11.2.6 정규분포 가능도와 켤레 사전분포 모형에서 베이지안 검정

정규분포 모집단 $\operatorname{N}(\mu,\sigma^2)$, $-\infty<\mu<+\infty$, $\sigma^2>0$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라 하고 $\boldsymbol{\theta}=(\mu,\sigma^2)^t$의 사전분포가

$$
\begin{cases}
(\sigma^2\text{이 주어진 조건에서 }\mu\text{의 조건부분포})\quad
\mu|_{\sigma^2}\sim\operatorname{N}(\mu_0,\sigma^2/\kappa_0)\\
(\sigma^2\text{의 역수의 분포})\quad
\nu_0\sigma_0^2/\sigma^2\sim\chi^2(\nu_0)
\end{cases}
$$

인 경우에 <정리 11.1.2>로부터 $\mu$의 주변 사후분포가 다음과 같이 주어지는 것을 알고 있다.

$$
\left.
\frac{\mu-\mu_n(\mathbf{x})}
{\sigma_n(\mathbf{x})/\sqrt{\kappa_n}}
\right|_{\mathbf{x}}
\sim t(\nu_n)
$$

$$
\kappa_n=n+\kappa_0,\quad
\mu_n(\mathbf{x})=(n+\kappa_0)^{-1}(n\bar{x}+\kappa_0\mu_0),
$$

$$
\nu_n=n+\nu_0,\quad
\nu_n\sigma_n^2(\mathbf{x})
=\nu_0\sigma_0^2+(n-1)s^2
+(\kappa_0^{-1}+n^{-1})^{-1}(\bar{x}-\mu_0)^2
$$

따라서 가설 $H_0:\mu\leq\mu_0$의 사후확률을 $t(\nu_n)$분포의 누적분포함수를 사용하여

$$
\operatorname{P}(\mu\leq\mu_0|\mathbf{X}=\mathbf{x})
=cdf_{t(\nu_n)}\left(
\frac{\mu_0-\mu_n(\mathbf{x})}
{\sigma_n(\mathbf{x})/\sqrt{\kappa_n}}
\right)
$$

와 같이 나타낼 수 있다. 그러므로 가설

$$
H_0:\mu\leq\mu_0
\quad vs\quad
H_1:\mu>\mu_0
$$

을 검정할 때 가설 $H_0$의 사후승산비는

$$
\begin{aligned}
&\frac{\operatorname{P}(\mu\leq\mu_0|\mathbf{X}=\mathbf{x})}
{1-\operatorname{P}(\mu\leq\mu_0|\mathbf{X}=\mathbf{x})}\\
&=
cdf_{t(\nu_n)}\left(
\frac{\mu_0-\mu_n(\mathbf{x})}
{\sigma_n(\mathbf{x})/\sqrt{\kappa_n}}
\right)
\bigg/
\left\{
1-cdf_{t(\nu_n)}\left(
\frac{\mu_0-\mu_n(\mathbf{x})}
{\sigma_n(\mathbf{x})/\sqrt{\kappa_n}}
\right)
\right\}
\end{aligned}
$$

로 주어지고 그 값은 R을 이용하여 계산할 수 있다.

#### 예 11.2.7 이항 가능도와 베타 사전분포 모형에서 베이지안 검정

베르누이 모집단 $\operatorname{Bernoulli}(\theta)$, $0\leq\theta\leq1$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라고 할 때, $\theta$의 사전분포가 $\operatorname{Beta}(\alpha_1,\alpha_2)$, $\alpha_1>0$, $\alpha_2>0$인 경우에 사후분포는

$$
\theta|_{\mathbf{X}=\mathbf{x}}
\sim\operatorname{Beta}(t+\alpha_1,n-t+\alpha_2),
\quad t=\sum_{i=1}^{n}x_i
$$

로 주어지는 것을 <예 11.1.1>로부터 알고 있다.

따라서 가설 $H_0:\theta\leq\theta_0$의 사후확률을 베타분포의 누적분포함수를 사용하여

$$
\operatorname{P}(\theta\leq\theta_0|\mathbf{X}=\mathbf{x})
=
cdf_{\operatorname{Beta}(t+\alpha_1,n-t+\alpha_2)}(\theta_0)
$$

와 같이 나타낼 수 있고, 이러한 누적확률은

$$
\operatorname{Beta}(r_1,r_2)
\overset{d}{=}
\frac{(r_1/r_2)F(2r_1,2r_2)}
{1+(r_1/r_2)F(2r_1,2r_2)}
$$

와 같은 베타분포와 F분포의 관계로부터 F분포의 누적확률을 이용하여 구할 수도 있다.

또한 표본크기가 큰 경우에는 사후분포의 정규근사

$$
\theta|_{\mathbf{X}=\mathbf{x}}
\approx\operatorname{N}\left(
\hat{\theta},
\hat{\theta}(1-\hat{\theta})/(n+\alpha_1+\alpha_2)
\right),
\quad\hat{\theta}=\hat{\theta}^{mean},
\quad n\to\infty
$$

로부터 가설 $H_0:\theta\leq\theta_0$의 사후확률을 근사할 수 있다. 즉 표준정규분포의 누적분포함수를 $\Phi$라고 하면 가설 $H_0:\theta\leq\theta_0$의 사후확률을

$$
\operatorname{P}(\theta\leq\theta_0|\mathbf{X}=\mathbf{x})
\simeq
\Phi\left(
\frac{\theta_0-\hat{\theta}}
{\sqrt{\hat{\theta}(1-\hat{\theta})/(n+\alpha_1+\alpha_2)}}
\right)
$$

와 같이 근사할 수 있고, 이로부터 가설

$$
H_0:\theta\leq\theta_0
\quad vs\quad
H_1:\theta>\theta_0
$$

을 검정하기 위한 가설 $H_0$의 사후승산비를 근사 계산할 수 있다.


## 베이즈추정량과 최소최대추정량 *(Bayes Estimators and Minimax Estimators)*

자료를 관측하기 전의 정보를 확률로 나타내는 사전분포를 전제로 하는 베이지안 추론에서는 주어진 자료로부터 갱신된 정보를 나타내는 사후분포가 추론의 근본이다. 즉 추정량의 선택이나 평가가 모두 주어진 자료로부터의 사후분포에 근거하여 이루어지고, 관측되지 않은 그러나 관측 가능하였던 자료는 추론의 근거로 여기지 않는다.

반면에 사전분포를 전제로 하지 않는 통계적 추론에서는 관측 가능한 모든 자료를 고려하여 특정한 추정량의 반복적 사용에서의 효용성을 평가의 근거로 여기는 것이다. 따라서 이러한 관점에서는 가능한 관측 결과가 반복되는 상대도수를[^141] 뜻하는 확률분포 $pdf(\mathbf{x}|\theta)$를 기준으로 하는 평균적인 효용성이 평가의 기준이 된다. 예를 들면 실수값 모수 $\theta$의 추정량 $\hat{\theta}=\hat{\theta}(\mathbf{X})$의 평균제곱오차라고 불리우는[^142]

$$
\begin{aligned}
MSE(\hat{\theta},\theta)
&=\operatorname{E}[(\hat{\theta}-\theta)^2|\theta]\\
&=
\begin{cases}
\displaystyle\int(\hat{\theta}(\mathbf{x})-\theta)^2
pdf(\mathbf{x}|\theta)d\mathbf{x}
&\text{(연속형 경우)}\\[8pt]
\displaystyle\sum_{\mathbf{x}}(\hat{\theta}(\mathbf{x})-\theta)^2
pdf(\mathbf{x}|\theta)
&\text{(이산형 경우)}
\end{cases}
\end{aligned}
$$

가 그와 같은 평가 기준 중의 하나이다.

> 각주
>
>[^141]: 이와 같이 확률을 반복되는 실험에서의 도수로만 해석하여 통계적 방법의 의미를 찾는다는 뜻에서 비(非)베이지안(non-Bayesian) 추론의 관점을 빈도적(頻度的, frequentist's) 관점이라고도 한다.
>
>[^142]: 이제까지의 $\operatorname{E}_{\theta}[(\hat{\theta}-\theta)^2]$와 같은 표현 대신 베이지안 관점에서는 $\theta$가 주어진 조건에서 $\mathbf{X}$의 분포에 대한 기댓값을 뜻하므로 조건부 기댓값을 나타내는 기호로서 $\operatorname{E}[(\hat{\theta}-\theta)^2|\theta]$와 같은 표현을 사용하기로 한다.
이러한 평균제곱오차를 이용하여 추정량의 비교 기준으로서 베이지안평균제곱오차[^143]

$$
r(\pi,\hat{\theta})=
\int_\Omega\operatorname{E}[(\hat{\theta}-\theta)^2|\theta]
\pi(\theta)d\theta
$$

또는 최대평균제곱오차

$$
\sup_{\theta\in\Omega}
\operatorname{E}[(\hat{\theta}-\theta)^2|\theta]
$$

가 보편적으로 사용되는 것은 8장에서 소개되었다. 이러한 비교 기준에서 최적의 추정량을 각각 베이즈추정량, 최소최대추정량이라고 한다.

>각주
>
>[^143]: 베이지안평균제곱오차 $r(\pi,\hat{\theta})$가 관측 자료 $\mathbf{X}$와 $\theta$에 대한 기댓값이라는 것을 강조하기 위하여
>
>    $$
>    r(\pi,\hat{\theta})
>    =\operatorname{E}^{(\mathbf{X},\theta)}
>    [(\hat{\theta}(\mathbf{X})-\theta)^2]
>    $$
>
>    또는
>
>    $$
>    r(\pi,\hat{\theta})
>    =\operatorname{E}^{\pi}
>    \{\operatorname{E}[(\hat{\theta}-\theta)^2|\theta]\}
>    $$
>
>    와 같이 나타내기도 한다.

**베이즈추정량과 최소최대추정량:**

(a) 베이즈추정량: 사전분포 $\pi$에 대한 베이지안평균제곱오차를 최소로 하는 추정량 $\hat{\theta}^{\pi}$를 $\theta$의 베이즈추정량이라고 한다. 즉

$$
r(\pi,\hat{\theta}^{\pi})=
\min_{\hat{\theta}}r(\pi,\hat{\theta})
$$

(b) 최소최대추정량: 최대평균제곱오차를 최소로 하는 추정량 $\hat{\theta}^{m}$를 $\theta$의 최소최대추정량 또는 미니맥스추정량이라고 한다. 즉

$$
\sup_{\theta\in\Omega}
\operatorname{E}[(\hat{\theta}^{m}-\theta)^2|\theta]
=
\inf_{\hat{\theta}}\sup_{\theta\in\Omega}
\operatorname{E}[(\hat{\theta}-\theta)^2|\theta]
$$

### 정리 11.3.1 베이즈추정량

확률밀도함수가 $f(x|\theta)$, $\theta\in\Omega\subseteq\mathbb{R}^1$인 모집단에서의 랜덤표본이 $X_1,\cdots,X_n$이고 모수 $\theta$의 사전확률밀도함수가 $\pi(\theta)$일 때, $\theta$의 베이즈추정량은 사후평균제곱오차(posterior mean squared error), 즉 $\mathbf{X}=(X_1,\cdots,X_n)^t=\mathbf{x}$가 주어진 조건에서 제곱오차의 기댓값

> 각주: 이 정리에서는 이러한 평균제곱오차의 기댓값이 항상 실수로 주어지는 것을 전제로 하고 있다.

$$
\operatorname{E}\{(\hat{\theta}(\mathbf{X})-\theta)^2
\mid\mathbf{X}=\mathbf{x}\}
$$

을 최소로 하는 사후평균으로 주어진다. 즉

$$
\hat{\theta}^{\pi}(\mathbf{x})
=\underset{\hat{\theta}}{\arg\min}
\operatorname{E}\{(\hat{\theta}-\theta)^2
\mid\mathbf{X}=\mathbf{x}\}
=\operatorname{E}(\theta|\mathbf{X}=\mathbf{x})
$$

- 정리 11.3.1에는 추정량이 실수 전체에서 값을 취할 수 있다는 조건도 필요하다. 추정량의 값이 비볼록집합으로 제한되는 경우에는 사후평균이 허용되는 추정값의 범위에 속하지 않을 수 있다.

#### 증명

베이지안평균제곱오차는 $\mathbf{X}$와 $\theta$의 결합분포에 대한 기댓값으로서

$$
r(\pi,\hat{\theta})
=\operatorname{E}^{(\mathbf{X},\theta)}
[(\hat{\theta}(\mathbf{X})-\theta)^2]
$$

과 같이 나타낼 수 있다. 한편 <정리 2.3.4>에 주어진 조건부기댓값의 성질로부터

$$
\begin{aligned}
r(\pi,\hat{\theta})
&=\operatorname{E}^{(\mathbf{X},\theta)}
[(\hat{\theta}(\mathbf{X})-\theta)^2]\\
&=\operatorname{E}[
\operatorname{E}\{(\hat{\theta}(\mathbf{X})-\theta)^2
\mid\mathbf{X}\}]
\end{aligned}
$$

임을 알 수 있다. 따라서 $\hat{\theta}^{*}(\mathbf{x})$를

$$
\hat{\theta}^{*}(\mathbf{x})
=\underset{\hat{\theta}}{\arg\min}
\operatorname{E}\{(\hat{\theta}-\theta)^2
\mid\mathbf{X}=\mathbf{x}\}
$$

라고 정의하면

$$
\operatorname{E}\{(\hat{\theta}(\mathbf{X})-\theta)^2
\mid\mathbf{X}=\mathbf{x}\}
\geq
\operatorname{E}\{(\hat{\theta}^{*}(\mathbf{X})-\theta)^2
\mid\mathbf{X}=\mathbf{x}\},
\quad\forall\hat{\theta}
$$

$$
\begin{aligned}
\therefore\quad
r(\pi,\hat{\theta})
&=\operatorname{E}[
\operatorname{E}\{(\hat{\theta}(\mathbf{X})-\theta)^2
\mid\mathbf{X}\}]\\
&\geq\operatorname{E}[
\operatorname{E}\{(\hat{\theta}^{*}(\mathbf{X})-\theta)^2
\mid\mathbf{X}\}]\\
&=r(\pi,\hat{\theta}^{*}),\quad\forall\hat{\theta}
\end{aligned}
$$

$$
\therefore\quad
\min_{\hat{\theta}}r(\pi,\hat{\theta})
=r(\pi,\hat{\theta}^{*}),
$$

즉

$$
\hat{\theta}^{\pi}(\mathbf{x})
=\hat{\theta}^{*}(\mathbf{x})
=\underset{\hat{\theta}}{\arg\min}
\operatorname{E}\{(\hat{\theta}-\theta)^2
\mid\mathbf{X}=\mathbf{x}\}
$$

한편 이러한 사후평균제곱오차를 최소로 하는 것이 사후평균임은 명백하다. 즉

$$
\underset{\hat{\theta}}{\arg\min}
\operatorname{E}\{(\theta-\hat{\theta})^2
\mid\mathbf{X}=\mathbf{x}\}
=\operatorname{E}(\theta|\mathbf{X}=\mathbf{x})
$$

<정리 11.3.1>은 $\boldsymbol{\theta}=(\mu,\sigma)^t$인 경우의 $(\hat{\mu}-\mu)^2/\sigma^2$, $(\hat{\sigma}/\sigma-1)^2$ 등과 같이 $\boldsymbol{\theta}$가 다차원 모수이고 추정 대상이 모수의 실수값 함수 $\eta=\eta(\boldsymbol{\theta})$일 때 추정 오차를 반영하는 일반적인 손실함수(損失函數, loss function) $L(\boldsymbol{\theta},\hat{\eta})$의 경우에도 사후기대손실을 최소화하는 원리가 성립한다.

이러한 손실함수에 대하여 추정량의 비교 기준으로서 베이지안평균손실을 뜻하는 함수

$$
\begin{aligned}
r(\pi,\hat{\eta})
&=\int_\Omega
\operatorname{E}[L(\boldsymbol{\theta},\hat{\eta}(\mathbf{X}))
\mid\boldsymbol{\theta}]
\pi(\boldsymbol{\theta})d\boldsymbol{\theta}\\
&=\operatorname{E}^{(\mathbf{X},\boldsymbol{\theta})}
[L(\boldsymbol{\theta},\hat{\eta}(\mathbf{X}))]
\end{aligned}
$$

을 베이즈위험함수(베이즈危險函數, Bayes risk function)라고 부르며, 이를 최소로 하는 추정량 $\hat{\eta}^{\pi}$를 손실함수가 $L(\boldsymbol{\theta},\hat{\eta})$인 경우의 베이즈추정량이라고 한다. 즉

$$
r(\pi,\hat{\eta}^{\pi})
=\min_{\hat{\eta}}r(\pi,\hat{\eta})
$$

이러한 베이즈추정량은 <정리 11.3.1>에서와 같이 사후기대손실(事後期待損失, posterior expected loss) $\operatorname{E}\{L(\boldsymbol{\theta},\hat{\eta})|\mathbf{X}=\mathbf{x}\}$을 최소로 하는 추정량으로 주어진다. 즉

$$
\hat{\eta}^{\pi}(\mathbf{x})
=\underset{\hat{\eta}}{\arg\min}
\operatorname{E}\{L(\boldsymbol{\theta},\hat{\eta})
\mid\mathbf{X}=\mathbf{x}\}
$$

베이즈추정량과 마찬가지로 최소최대추정량도 이러한 손실함수의 경우로 일반화된다. 즉 최대평균손실을 최소로 하는 추정량 $\hat{\eta}^{m}$을 손실함수가 $L(\boldsymbol{\theta},\hat{\eta})$인 경우의 최소최대추정량이라고 한다. 즉

$$
\sup_{\boldsymbol{\theta}\in\Omega}
\operatorname{E}[L(\boldsymbol{\theta},\hat{\eta}^{m})
\mid\boldsymbol{\theta}]
=
\inf_{\hat{\eta}}
\sup_{\boldsymbol{\theta}\in\Omega}
\operatorname{E}[L(\boldsymbol{\theta},\hat{\eta})
\mid\boldsymbol{\theta}]
$$

#### 예 11.3.1 이항 가능도와 베타 사전분포 모형에서 베이즈추정량

베르누이 모집단 $\operatorname{Bernoulli}(\theta)$, $0\leq\theta\leq1$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라고 할 때, $\theta$의 사전분포가 $\operatorname{Beta}(\alpha_1,\alpha_2)$, $\alpha_1>0$, $\alpha_2>0$이고 손실함수가 제곱오차인

$$
L(\theta,\hat{\theta})=(\hat{\theta}-\theta)^2
$$

인 경우의 베이즈추정량은 <정리 11.3.1>로부터 사후평균 $\operatorname{E}(\theta|\mathbf{X}=\mathbf{x})$로 주어진다. 따라서 <예 11.1.1>과 <예 11.2.3>으로부터 이 경우의 베이즈추정량은

$$
\hat{\theta}^{\pi}
=\operatorname{E}(\theta|\mathbf{X}=\mathbf{x})
=\frac{t+\alpha_1}{n+\alpha_1+\alpha_2},
\quad t=\sum_{i=1}^{n}x_i
$$

#### 예 11.3.2 정규분포 가능도와 켤레 사전분포 모형에서 모평균의 베이즈추정량

정규분포 모집단 $\operatorname{N}(\mu,\sigma^2)$, $-\infty<\mu<+\infty$, $\sigma^2>0$에서의 랜덤표본을 $\mathbf{X}=(X_1,\cdots,X_n)^t$이라 하고 $\boldsymbol{\theta}=(\mu,\sigma^2)^t$의 사전분포가

$$
\begin{cases}
(\sigma^2\text{이 주어진 조건에서 }\mu\text{의 조건부분포})\quad
\mu|_{\sigma^2}\sim\operatorname{N}(\mu_0,\sigma^2/\kappa_0)\\[4pt]
(\sigma^2\text{의 역수의 분포})\quad
\nu_0\sigma_0^2/\sigma^2\sim\chi^2(\nu_0)
\end{cases}
$$

이고 손실함수가

$$
L(\boldsymbol{\theta},\hat{\mu})
=(\hat{\mu}-\mu)^2/\sigma^2
$$

인 경우에 $\mu$의 베이즈추정량은 사후기대손실

$$
\operatorname{E}[(\hat{\mu}-\mu)^2/\sigma^2
\mid\mathbf{X}=\mathbf{x}]
$$

을 최소로 하는 추정량 $\hat{\mu}$으로 주어진다. 따라서 베이즈추정량은

$$
\operatorname{E}[2(\hat{\mu}^{\pi}-\mu)/\sigma^2
\mid\mathbf{X}=\mathbf{x}]=0,
$$

즉

$$
\hat{\mu}^{\pi}
=\operatorname{E}(\mu\sigma^{-2}|\mathbf{X}=\mathbf{x})/
\operatorname{E}(\sigma^{-2}|\mathbf{X}=\mathbf{x})
$$

로 주어진다.

한편 <정리 11.1.2>로부터 $\boldsymbol{\theta}=(\mu,\sigma^2)^t$의 결합사후분포는 다음과 같이 주어진다.

$$
\begin{cases}
\mu|_{\sigma^2,\mathbf{x}}
\sim\operatorname{N}(\mu_n(\mathbf{x}),\sigma^2/\kappa_n)\\[6pt]
\left.\nu_n\sigma_n^2(\mathbf{x})/\sigma^2\right|_{\mathbf{x}}
\sim\chi^2(\nu_n)
\end{cases}
$$

$$
\kappa_n=n+\kappa_0,\quad
\nu_n=n+\nu_0,\quad
s^2=\sum_{i=1}^{n}(x_i-\bar{x})^2/(n-1),
$$

$$
\mu_n(\mathbf{x})
=(n+\kappa_0)^{-1}(n\bar{x}+\kappa_0\mu_0),
$$

$$
\nu_n\sigma_n^2(\mathbf{x})
=\nu_0\sigma_0^2+(n-1)s^2
+(\kappa_0^{-1}+n^{-1})^{-1}(\bar{x}-\mu_0)^2
$$

따라서

$$
\begin{aligned}
\operatorname{E}(\mu\sigma^{-2}|\mathbf{X}=\mathbf{x})
&=\operatorname{E}[
\operatorname{E}(\mu\sigma^{-2}|\sigma^2,\mathbf{X}=\mathbf{x})
\mid\mathbf{X}=\mathbf{x}]\\
&=\operatorname{E}[
\sigma^{-2}\operatorname{E}(\mu|\sigma^2,\mathbf{X}=\mathbf{x})
\mid\mathbf{X}=\mathbf{x}]\\
&=\operatorname{E}(\sigma^{-2}\mu_n(\mathbf{x})
\mid\mathbf{X}=\mathbf{x})\\
&=\mu_n(\mathbf{x})
\operatorname{E}(\sigma^{-2}|\mathbf{X}=\mathbf{x})
\end{aligned}
$$

$$
\begin{aligned}
\therefore\quad\hat{\mu}^{\pi}
&=\operatorname{E}(\mu\sigma^{-2}|\mathbf{X}=\mathbf{x})/
\operatorname{E}(\sigma^{-2}|\mathbf{X}=\mathbf{x})\\
&=\mu_n(\mathbf{x})\\
&=(n+\kappa_0)^{-1}(n\bar{x}+\kappa_0\mu_0)
\end{aligned}
$$

#### 예 11.3.3 정규분포 가능도와 켤레 사전분포 모형에서 모분산의 베이즈추정량

<예 11.3.2>에서 손실함수가 다음과 같을 때 $\sigma^2$의 베이즈추정량에 대하여 생각해 보자.

$$
L(\boldsymbol{\theta},\widehat{\sigma^2})
=(\widehat{\sigma^2}/\sigma^2-1)^2
$$

이 경우에 $\sigma^2$의 베이즈추정량은 사후기대손실

$$
\operatorname{E}[(\widehat{\sigma^2}/\sigma^2-1)^2
\mid\mathbf{X}=\mathbf{x}]
$$

을 최소로 하는 추정량 $\widehat{\sigma^2}$으로 주어진다. 따라서 베이즈추정량은

$$
\operatorname{E}[
2(\widehat{\sigma^2}^{\pi}/\sigma^2-1)\sigma^{-2}
\mid\mathbf{X}=\mathbf{x}]=0,
$$

즉

$$
\widehat{\sigma^2}^{\pi}
=\operatorname{E}(\sigma^{-2}|\mathbf{X}=\mathbf{x})/
\operatorname{E}(\sigma^{-4}|\mathbf{X}=\mathbf{x})
$$

한편 <정리 11.1.2>로부터 $\sigma^2$의 사후분포는

$$
\left.\nu_n\sigma_n^2(\mathbf{x})/\sigma^2\right|_{\mathbf{x}}
\sim\chi^2(\nu_n)
$$

$$
\nu_n=n+\nu_0,\quad
s^2=\sum_{i=1}^{n}(x_i-\bar{x})^2/(n-1)
$$

$$
\nu_n\sigma_n^2(\mathbf{x})
=\nu_0\sigma_0^2+(n-1)s^2+
(\kappa_0^{-1}+n^{-1})^{-1}(\bar{x}-\mu_0)^2
$$

$$
\begin{aligned}
\therefore\quad\widehat{\sigma^2}^{\pi}
&=\operatorname{E}(\sigma^{-2}|\mathbf{X}=\mathbf{x})/
\operatorname{E}(\sigma^{-4}|\mathbf{X}=\mathbf{x})\\
&=\nu_n\sigma_n^2(\mathbf{x})\nu_n/(2\nu_n+\nu_n^2)\\
&=\frac{\nu_n}{\nu_n+2}\sigma_n^2(\mathbf{x})
\end{aligned}
$$

따라서 이 경우의 베이즈추정량은 사후분포의 최빈값과 일치하는 것을 <예 11.2.2>로부터 알 수 있다.

### 정리 11.3.2 베이즈추정량과 최소최대추정량

모수 $\theta\in\Omega$에 의존하는 모집단에서의 랜덤표본 $\mathbf{X}=(X_1,\cdots,X_n)^t$을 이용한 $\eta=\eta(\theta)$의 추정량 $\hat{\eta}=\hat{\eta}(\mathbf{X})$에 대하여 손실함수가 $L(\theta,\hat{\eta})$이라고 할 때, 다음 두 조건을 만족하는 추정량 $\hat{\eta}^{*}$는 최소최대추정량이다.

(a) (상수의 위험함수)[^145] 평균손실 $R_{\hat{\eta}^{*}}(\theta)=\operatorname{E}[L(\theta,\hat{\eta}^{*})|\theta]$이 $\theta$의 함수로서 상수 함수이다. 즉

> 각주: 일반적으로 추정량 $\hat{\eta}$에 대하여 평균손실 $R_{\hat{\eta}}(\theta)=\operatorname{E}[L(\theta,\hat{\eta})|\theta]$을 $\theta$의 함수로서 $\hat{\eta}$의 위험함수(危險函數, risk function)라고 한다.
$$
R_{\hat{\eta}^{*}}(\theta)
=R_{\hat{\eta}^{*}}(\theta_0)
\quad\forall\theta\in\Omega
\quad(\exists\theta_0\in\Omega)
$$

(b) (베이즈추정량) $\hat{\eta}^{*}$가 베이즈추정량이 되는 사전확률분포 $\pi$가 존재한다.

#### 증명

조건 (a)로부터 $\pi$가 확률분포이므로

$$
\begin{aligned}
\sup_{\theta\in\Omega}R_{\hat{\eta}^{*}}(\theta)
&=R_{\hat{\eta}^{*}}(\theta_0)\\
&=\int_\Omega R_{\hat{\eta}^{*}}(\theta_0)\pi(\theta)d\theta\\
&=\int_\Omega R_{\hat{\eta}^{*}}(\theta)\pi(\theta)d\theta\\
&=r(\pi,\hat{\eta}^{*})
\end{aligned}
$$

한편 조건 (b)로부터

$$
\begin{aligned}
r(\pi,\hat{\eta}^{*})
&=r(\pi,\hat{\eta}^{\pi})\\
&=\min_{\hat{\eta}}r(\pi,\hat{\eta})\\
&=\min_{\hat{\eta}}\int_\Omega R_{\hat{\eta}}(\theta)
\pi(\theta)d\theta\\
&\leq\inf_{\hat{\eta}}\sup_{\theta\in\Omega}
R_{\hat{\eta}}(\theta)
\end{aligned}
$$

$$
\therefore\quad
\sup_{\theta\in\Omega}R_{\hat{\eta}^{*}}(\theta)
\leq
\inf_{\hat{\eta}}\sup_{\theta\in\Omega}R_{\hat{\eta}}(\theta)
$$

즉

$$
\sup_{\theta\in\Omega}R_{\hat{\eta}^{*}}(\theta)
=
\inf_{\hat{\eta}}\sup_{\theta\in\Omega}R_{\hat{\eta}}(\theta)
$$

>- 정리 11.3.2 및 정리 11.3.3의 증명에서 마지막 등식은 최소최대위험의 정의에 의하여 항상 성립하는 다음 부등식을 함께 적용한 결과이다.
>
>$$
>\inf_{\hat{\eta}}\sup_{\theta\in\Omega}R_{\hat{\eta}}(\theta)
>\leq
>\sup_{\theta\in\Omega}R_{\hat{\eta}^{*}}(\theta)
>$$

#### 예 11.3.4 이항분포 모형에서 최소최대추정량

베르누이 모집단 $\operatorname{Bernoulli}(\theta)$, $0\leq\theta\leq1$에서의 랜덤표본 $\mathbf{X}=(X_1,\cdots,X_n)^t$을 이용하여 $\theta$를 추정할 때 제곱오차 손실함수

$$
L(\theta,\hat{\theta})=(\hat{\theta}-\theta)^2
$$

에 대한 최소최대추정량을 구하여라.

**[풀이]** $\theta$의 사전분포가 $\operatorname{Beta}(\alpha_1,\alpha_2)$인 경우에 <예 11.3.1>로부터 베이즈추정량은 사후평균으로서 다음과 같이 주어지는 것을 알고 있다.

$$
\begin{aligned}
\hat{\theta}^{mean}
&=\frac{t+\alpha_1}{n+\alpha_1+\alpha_2}\\
&=\frac{n}{n+\alpha_1+\alpha_2}\frac{t}{n}
+\frac{\alpha_1+\alpha_2}{n+\alpha_1+\alpha_2}
\frac{\alpha_1}{\alpha_1+\alpha_2},
\quad t=\sum_{i=1}^{n}x_i
\end{aligned}
$$

한편 $a\hat{\theta}+b$ $\left(0<a<1,b>0,\hat{\theta}=\dfrac{t}{n}\right)$꼴의 추정량에 대하여 위험함수가

$$
\operatorname{E}[((a\hat{\theta}+b)-\theta)^2|\theta]
=a^2\theta(1-\theta)/n+(b+(a-1)\theta)^2
$$

로 주어지므로, 상수의 위험함수를 가질 조건은

$$
(1-a)^2=a^2/n,\quad
a^2/n-2b(1-a)=0
$$

$$
\therefore\quad
a=\frac{n}{n+\sqrt{n}},\quad
b=\frac{\sqrt{n}/2}{n+\sqrt{n}}
$$

따라서 추정량

$$
\hat{\theta}^{*}
=\frac{n}{n+\sqrt{n}}\frac{t}{n}
+\frac{\sqrt{n}/2}{n+\sqrt{n}}
$$

은 사전분포가 $\operatorname{Beta}(\sqrt{n}/2,\sqrt{n}/2)$일 때의 베이즈추정량으로서 상수의 위험함수를 가진다. 그러므로 <정리 11.3.2>로부터 이 추정량이 제곱오차 손실함수에 대한 최소최대추정량이다.[^146]

> 각주: 이 최소최대추정량과 최대가능도추정량의 비교를 위하여는 연습문제 (8.1)을 참조하기 바란다.

### 정리 11.3.3 최소호의 사전분포열과 최소최대추정량

모수 $\theta\in\Omega$에 의존하는 모집단에서의 랜덤표본 $\mathbf{X}=(X_1,\cdots,X_n)^t$을 이용한 $\eta=\eta(\theta)$의 추정량 $\hat{\eta}=\hat{\eta}(\mathbf{X})$에 대하여 손실함수가 $L(\theta,\hat{\eta})$이라고 할 때, 다음 조건을 만족하는 추정량 $\hat{\eta}^{*}$는 최소최대추정량이다.

(추정을 가장 어렵게 하는 사전분포[^147] 열의 존재) 사전확률분포 $\pi_k$와 그에 대한 베이즈추정량 $\hat{\eta}^{\pi_k}$ $(k=1,2,\cdots)$의 열에 대하여

> 각주: 이러한 사전확률분포의 열 $\{\pi_k;k=1,2,\cdots\}$을 최소호의(最小好意, least favorable) 사전분포열이라고 한다.

$$
\lim_{k\to\infty}r(\pi_k,\hat{\eta}^{\pi_k})
\geq\sup_{\theta\in\Omega}R_{\hat{\eta}^{*}}(\theta)
$$

#### 증명

사전확률분포 $\pi_k$와 그에 대한 베이즈추정량의 정의로부터

$$
\begin{aligned}
r(\pi_k,\hat{\eta}^{\pi_k})
&=\min_{\hat{\eta}}r(\pi_k,\hat{\eta})\\
&=\min_{\hat{\eta}}\int_\Omega
R_{\hat{\eta}}(\theta)\pi_k(\theta)d\theta\\
&\leq
\inf_{\hat{\eta}}\sup_{\theta\in\Omega}
R_{\hat{\eta}}(\theta)
\quad(k=1,2,\cdots)
\end{aligned}
$$

따라서 주어진 조건의 부등식으로부터

$$
\inf_{\hat{\eta}}\sup_{\theta\in\Omega}R_{\hat{\eta}}(\theta)
\geq\lim_{k\to\infty}r(\pi_k,\hat{\eta}^{\pi_k})
\geq\sup_{\theta\in\Omega}R_{\hat{\eta}^{*}}(\theta)
$$

$$
\therefore\quad
\sup_{\theta\in\Omega}R_{\hat{\eta}^{*}}(\theta)
=
\inf_{\hat{\eta}}\sup_{\theta\in\Omega}R_{\hat{\eta}}(\theta)
$$

#### 예 11.3.5 정규분포 모형에서 모평균의 최소최대추정량

정규분포 모집단 $\operatorname{N}(\mu,\sigma^2)$, $-\infty<\mu<+\infty$, $\sigma^2>0$에서의 랜덤표본 $\mathbf{X}=(X_1,\cdots,X_n)^t$을 이용하여 $\mu$를 추정할 때 손실함수

$$
L(\boldsymbol{\theta},\hat{\mu})
=(\hat{\mu}-\mu)^2/\sigma^2
$$

에 대한 최소최대추정량을 구하여라.

**[풀이]** $\boldsymbol{\theta}=(\mu,\sigma^2)^t$의 사전분포가 <정리 11.1.2>의 켤레 사전분포인 경우에 베이즈추정량은 다음과 같이 주어지는 것을 <예 11.3.2>로부터 알고 있다.

$$
\hat{\mu}^{\pi}=\mu_n(\mathbf{x})
=(n+\kappa_0)^{-1}(n\bar{x}+\kappa_0\mu_0)
$$

한편 <정리 11.1.2>에 주어진 $\boldsymbol{\theta}=(\mu,\sigma^2)^t$의 결합사후분포로부터

$$
\mu|_{\sigma^2,\mathbf{x}}
\sim\operatorname{N}(\mu_n(\mathbf{x}),\sigma^2/\kappa_n),
\quad\kappa_n=n+\kappa_0
$$

$$
\therefore\quad
\operatorname{E}[(\mu-\hat{\mu}^{\pi})^2/\sigma^2
\mid\sigma^2,\mathbf{X}=\mathbf{x}]
=1/(n+\kappa_0)
$$

따라서 베이즈추정량의 베이즈위험함수는

$$
\begin{aligned}
r(\pi,\hat{\mu}^{\pi})
&=\operatorname{E}^{(\mathbf{X},\boldsymbol{\theta})}
[(\hat{\mu}^{\pi}-\mu)^2/\sigma^2]\\
&=\operatorname{E}[
\operatorname{E}[(\mu-\hat{\mu}^{\pi})^2/\sigma^2
\mid\sigma^2,\mathbf{X}]]\\
&=1/(n+\kappa_0)
\end{aligned}
$$

그러므로 <정리 11.1.2>의 켤레 사전분포

$$
\begin{cases}
\mu|_{\sigma^2}\sim\operatorname{N}(\mu_0,\sigma^2/\kappa_0)\\
\nu_0\sigma_0^2/\sigma^2\sim\chi^2(\nu_0)
\end{cases}
$$

에서 $\kappa_0=1/k$이라고 하고 이 사전분포 열을 $\pi_k$ $(k=1,2,\cdots)$라고 하면

$$
\lim_{k\to\infty}r(\pi_k,\hat{\mu}^{\pi_k})
=\lim_{k\to\infty}\frac{1}{n+1/k}
=\frac{1}{n}
$$

한편 표본평균 $\hat{\mu}^{*}=\bar{X}$에 대하여 위험함수가

$$
\operatorname{E}[(\hat{\mu}^{*}-\mu)^2/\sigma^2
\mid\boldsymbol{\theta}]
=\frac{1}{n},
\quad\forall\boldsymbol{\theta}\in\Omega
$$

로 주어지므로 다음과 같이 <정리 11.3.3>에 주어진 조건이 성립하는 것을 알 수 있다.

$$
\therefore\quad
\sup_{\boldsymbol{\theta}\in\Omega}
\operatorname{E}[(\hat{\mu}^{*}-\mu)^2/\sigma^2
\mid\boldsymbol{\theta}]
=\frac{1}{n}
\leq\lim_{k\to\infty}r(\pi_k,\hat{\mu}^{\pi_k})
$$

따라서 표본평균 $\hat{\mu}^{*}=\bar{X}$가 주어진 손실함수에 대한 최소최대추정량이다.

>추가: Bayesian 관점 vs Frequentist 관점