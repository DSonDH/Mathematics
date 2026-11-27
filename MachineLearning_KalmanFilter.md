칼만 필터를 이해하려면 먼저 상태공간모형(State Space Model)이 무엇을 표현하는지부터 이해해야 한다. 특히 $x$, $y$, $\dot{x}$, $\hat{x}$, $\hat{y}$는 각각 서로 다른 대상을 의미하며, 미분과 추정을 구분해야 한다.

연속시간 상태공간모형부터 시작하여 상태 추정기, 오차방정식, 칼만 필터로 이어지는 과정을 순서대로 설명한다.

# 1. 상태(State)와 관측(Observation)

어떤 물리적 시스템이 시간에 따라 변화한다고 가정한다.

## 1.1. 상태변수 $x(t)$

시스템의 내부 상태를 설명하는 변수들의 집합이다.

$$
x(t)=
\begin{pmatrix}
x_1(t)\\
x_2(t)\\
\vdots\\
x_n(t)
\end{pmatrix}
\in\mathbb R^n
$$

예를 들어 이동하는 물체의 상태를 위치와 속도로 구성할 수 있다.

$$
x(t)=
\begin{pmatrix}
p(t)\\
u(t)
\end{pmatrix}
$$

- $p(t)$: 시점 $t$에서의 실제 위치
- $u(t)$: 시점 $t$에서의 실제 속도

해양 시스템이라면 다음과 같이 구성할 수도 있다.

$$
x(t)=
\begin{pmatrix}
\eta_1(t)\\
\vdots\\
\eta_n(t)
\end{pmatrix}
$$

여기서 $\eta_i(t)$는 공간상의 $i$번째 지점에서의 실제 해수면 높이이다.

중요한 점은 $x(t)$가 **실제로 존재하는 시스템의 상태이지만, 반드시 직접 관측할 수 있는 것은 아니라는 점**이다.

## 1.2. 관측변수 $y(t)$

관측장비 등을 통해 실제로 얻는 데이터를 의미한다.

$$
y(t)=
\begin{pmatrix}
y_1(t)\\
\vdots\\
y_m(t)
\end{pmatrix}
\in\mathbb R^m
$$

예를 들어 물체의 위치만 측정할 수 있고 속도는 직접 측정할 수 없다면,

$$
x(t)=
\begin{pmatrix}
p(t)\\
u(t)
\end{pmatrix}
$$

이지만 관측변수는

$$
y(t)=p(t)+v(t)
$$

이다.

여기서 $v(t)$는 측정오차이다.

즉, 상태변수와 관측변수의 차원은 반드시 같을 필요가 없다.

# 2. 표기법 정리

칼만 필터에서 자주 등장하는 표기는 다음과 같다.

| 기호 | 의미 |
|---|---|
| $x(t)$ | 실제 시스템의 상태 |
| $\dot{x}(t)$ | 실제 상태의 시간에 대한 변화율 |
| $\hat{x}(t)$ | 실제 상태 $x(t)$에 대한 추정값 |
| $\dot{\hat{x}}(t)$ | 상태 추정값의 시간에 대한 변화율 |
| $y(t)$ | 실제로 얻은 관측값 |
| $\dot{y}(t)$ | 관측값의 시간에 대한 변화율 |
| $\hat{y}(t)$ | 상태 추정값으로부터 계산한 관측값의 추정치 |
| $\dot{\hat{y}}(t)$ | 관측 추정값의 시간에 대한 변화율 |
| $\varepsilon(t)$ | 실제 상태와 추정 상태의 차이 |
| $\dot{\varepsilon}(t)$ | 추정 오차의 시간에 대한 변화율 |

점(dot)은 시간에 대한 미분을 의미한다.

$$
\dot{x}(t):=\frac{dx(t)}{dt}
$$

모자(hat)는 추정값을 의미한다.

$$
\hat{x}(t):=\text{estimate of }x(t)
$$

따라서

$$
\dot{\hat{x}}(t)
=\frac{d\hat{x}(t)}{dt}
$$

는 추정값이 시간에 따라 얼마나 변화하는지를 의미한다.

참고로 원문의 모형에서는 $\dot y$가 사용되지 않는다. 또한 확률적 백색잡음을 포함하는 모형에서 $y(t)$를 일반적인 함수처럼 미분할 수 있다고 가정해서는 안 된다.

# 3. 상태방정식(State Equation)

원문에 제시된 실제 시스템의 상태방정식은 다음과 같다.

$$
\boxed{\dot{x}(t)=Ax(t)+\omega(t)}
$$

이 식은 현재 상태 $x(t)$가 주어졌을 때 상태가 시간에 따라 어떻게 변화하는지를 정의하는 미분방정식이다.

각 구성요소의 차원은 다음과 같다.

$$
\begin{aligned}
x(t)&\in\mathbb R^n\\
\dot{x}(t)&\in\mathbb R^n\\
A&\in\mathbb R^{n\times n}\\
\omega(t)&\in\mathbb R^n
\end{aligned}
$$

## 3.1. 상태전이 행렬 $A$

$A$는 현재 상태가 각 상태변수의 변화율에 어떻게 영향을 주는지를 나타내는 행렬이다. 엄밀하게는 연속시간의 시스템 행렬(system matrix)이라고 한다.

예를 들어 물체가 가속도 없이 이동한다고 가정하자.

$$
x(t)=
\begin{pmatrix}
p(t)\\
u(t)
\end{pmatrix}
$$

위치의 미분은 속도이고, 속도의 미분인 가속도는 0이다.

$$
\begin{aligned}
\dot p(t)&=u(t)\\
\dot u(t)&=0
\end{aligned}
$$

이를 행렬식으로 표현하면,

$$
\begin{pmatrix}
\dot p(t)\\
\dot u(t)
\end{pmatrix}
=
\begin{pmatrix}
0&1\\
0&0
\end{pmatrix}
\begin{pmatrix}
p(t)\\
u(t)
\end{pmatrix}
$$

이다.

즉,

$$
\dot{x}(t)=Ax(t)
$$

이며,

$$
A=
\begin{pmatrix}
0&1\\
0&0
\end{pmatrix}
$$

이다.

여기서 $A$는 물체의 운동법칙을 행렬 형태로 표현한 것이다.

## 3.2. 시스템 잡음 $\omega(t)$

실제 시스템은 주어진 모델대로만 변화하지 않는다.

예를 들어 가속도가 0이라고 가정했지만 실제로는 바람이나 마찰 등에 의해 가속도가 발생할 수 있다.

$$
\begin{aligned}
\dot p(t)&=u(t)\\
\dot u(t)&=a(t)
\end{aligned}
$$

따라서

$$
\dot{x}(t)=
\underbrace{
\begin{pmatrix}
0&1\\
0&0
\end{pmatrix}
\begin{pmatrix}
p(t)\\
u(t)
\end{pmatrix}
}_{\text{모델에 의해 설명되는 변화율}}
+
\underbrace{
\begin{pmatrix}
0\\
a(t)
\end{pmatrix}
}_{\text{모델에 포함되지 않은 변화율}}
$$

이다.

일반화하면,

$$
\boxed{\dot{x}=Ax+\omega}
$$

가 된다.

이때 $\omega$를 시스템 잡음(process noise)이라고 한다.

# 4. 관측방정식(Observation Equation)

실제 상태 $x(t)$와 실제로 관측되는 값 $y(t)$의 관계를 다음과 같이 정의한다.

$$
\boxed{y(t)=Hx(t)+v(t)}
$$

여기서

$$
\begin{aligned}
H&\in\mathbb R^{m\times n}\\
v(t)&\in\mathbb R^m
\end{aligned}
$$

이다.

## 4.1. 관측행렬 $H$

실제 상태변수 중 무엇을 어떻게 관측하는지를 정의한다.

앞선 물체의 사례에서 위치만 관측할 수 있다면,

$$
H=\begin{pmatrix}1&0\end{pmatrix}
$$

이다.

따라서

$$
y(t)=
\begin{pmatrix}1&0\end{pmatrix}
\begin{pmatrix}
p(t)\\
u(t)
\end{pmatrix}
+v(t)
$$

즉,

$$
y(t)=p(t)+v(t)
$$

이다.

반대로 위치와 속도를 모두 관측한다면,

$$
H=
\begin{pmatrix}
1&0\\
0&1
\end{pmatrix}
$$

로 표현할 수 있다.

## 4.2. 관측 잡음 $v(t)$

측정장비의 오차 등을 표현하는 확률변수이다.

실제 위치가 10m이지만 측정값이 10.3m라면,

$$
\begin{aligned}
p(t)&=10\\
v(t)&=0.3\\
y(t)&=10.3
\end{aligned}
$$

이다.

시스템 잡음과 관측 잡음은 의미가 다르다.

- $\omega$: 실제 상태가 모델의 운동법칙과 다르게 변화하는 원인
- $v$: 실제 상태가 관측되는 과정에서 발생하는 오차

# 5. 상태 추정값 $\hat{x}(t)$

지금까지 실제 시스템을 다음과 같이 정의하였다.

$$
\begin{cases}
\dot{x}=Ax+\omega\\
y=Hx+v
\end{cases}
$$

그러나 우리는 일반적으로 실제 상태 $x(t)$를 알지 못하며, 잡음 $\omega(t)$, $v(t)$의 실현값 역시 알지 못한다.

따라서 모델 $A$와 관측값 $y(t)$를 이용하여 $x(t)$를 추정한다.

이를

$$
\hat{x}(t)
$$

라고 표기한다.

## 5.1. 모델만 이용한 상태 추정

가장 단순한 추정 방법은 실제 시스템의 상태방정식에서 잡음을 제외하는 것이다.

$$
\boxed{\dot{\hat{x}}=A\hat{x}}
$$

실제 시스템은

$$
\dot{x}=Ax+\omega
$$

에 따라 변화하지만, 추정 시스템은

$$
\dot{\hat{x}}=A\hat{x}
$$

에 따라 변화한다.

두 시스템의 초기조건이 다르거나 시스템 잡음이 발생하면 $x(t)$와 $\hat{x}(t)$는 서로 다른 값을 갖게 된다.

## 5.2. 상태 추정값에 대응하는 관측 추정값

실제 상태의 관측 과정이

$$
y=Hx+v
$$

이므로, 상태 추정값으로부터 예상되는 관측값을 다음과 같이 정의한다.

$$
\boxed{\hat{y}=H\hat{x}}
$$

예를 들어 실제 상태가

$$
x=
\begin{pmatrix}
10\\
2
\end{pmatrix}
$$

이고 추정 상태가

$$
\hat{x}=
\begin{pmatrix}
8\\
1.5
\end{pmatrix}
$$

이며 위치만 관측한다면,

$$
H=\begin{pmatrix}1&0\end{pmatrix}
$$

이므로

$$
\hat{y}=8
$$

이다.

만약 관측값이 $y=10.3$이라면

$$
y-\hat{y}=10.3-8=2.3
$$

이 된다.

이 차이를 혁신(innovation) 또는 관측 잔차라고 한다.

실제 상태 추정 오차 $x-\hat{x}$는 $x$를 모르기 때문에 직접 계산할 수 없지만, 관측 잔차 $y-\hat{y}$는 계산할 수 있다.

이것이 상태 추정기의 핵심이다.

# 6. 관측값을 이용한 상태 추정기의 보정

모델만 이용하면

$$
\dot{\hat{x}}=A\hat{x}
$$

이다.

여기에 관측 잔차를 활용하는 보정항을 추가한다.

$$
\boxed{
\dot{\hat{x}}
=A\hat{x}+K(y-\hat{y})
}
$$

또는 $\hat{y}=H\hat{x}$를 대입하여

$$
\boxed{
\dot{\hat{x}}
=A\hat{x}+K(y-H\hat{x})
}
$$

로 표현한다.

이 식은 실제 시스템의 상태방정식으로부터 필연적으로 유도되는 식이 아니다. **상태 추정을 위해 설계한 추정기의 구조이다.**

여기서 각 항의 역할은 다음과 같다.

- $A\hat{x}$: 시스템의 운동법칙에 따른 변화율
- $y-H\hat{x}$: 실제 관측값과 예상 관측값의 차이
- $K$: 관측 잔차를 상태변수의 보정량으로 변환하는 이득 행렬

$$
K\in\mathbb R^{n\times m}
$$

이므로, 관측하지 못한 상태변수에 대해서도 보정할 수 있다.

전체 구조는 다음과 같다.

```mermaid
flowchart TD
    X["실제 상태 x"] --> H["관측 과정 Hx + v"]
    H --> Y["관측값 y"]
    XH["추정 상태 x̂"] --> YH["예상 관측값 Hx̂"]
    Y --> R["관측 잔차 y − Hx̂"]
    YH --> R
    R --> K["보정항 K(y − Hx̂)"]
    XH --> A["모델 변화율 Ax̂"]
    A --> U["추정 상태의 변화율"]
    K --> U
    U --> XH
```

이러한 구조를 갖는 추정기를 선형 상태 관측기(Luenberger observer)라고 한다.

아직 칼만 필터라고 할 수는 없다. $K$를 어떤 기준으로 선택하는지 결정하지 않았기 때문이다.

# 7. 추정 오차방정식의 유도

실제 시스템과 추정 시스템을 다시 정리한다.

실제 시스템:

$$
\begin{cases}
\dot{x}=Ax+\omega\\
y=Hx+v
\end{cases}
$$

추정 시스템:

$$
\begin{cases}
\dot{\hat{x}}=A\hat{x}+K(y-\hat{y})\\
\hat{y}=H\hat{x}
\end{cases}
$$

이제 추정 오차를 다음과 같이 정의한다.

$$
\boxed{\varepsilon(t):=x(t)-\hat{x}(t)}
$$

시간에 대해 미분하면,

$$
\dot{\varepsilon}(t)
=\dot{x}(t)-\dot{\hat{x}}(t)
$$

이다.

상태방정식과 추정방정식을 각각 대입하면,

$$
\dot{\varepsilon}
=Ax+\omega-
\left[A\hat{x}+K(y-\hat{y})\right]
$$

이다.

정리하면,

$$
\dot{\varepsilon}
=A(x-\hat{x})+\omega-K(y-\hat{y})
$$

이다.

여기에

$$
\begin{aligned}
y&=Hx+v\\
\hat{y}&=H\hat{x}
\end{aligned}
$$

를 대입한다.

$$
\begin{aligned}
\dot{\varepsilon}
&=A(x-\hat{x})+\omega
-K(Hx+v-H\hat{x})\\
&=A(x-\hat{x})+\omega
-KH(x-\hat{x})-Kv\\
&=(A-KH)(x-\hat{x})+\omega-Kv
\end{aligned}
$$

따라서

$$
\boxed{
\dot{\varepsilon}
=(A-KH)\varepsilon+\omega-Kv
}
$$

이다.

원문의

$$
\dot{\varepsilon}=(A-KH)\varepsilon
$$

는 잡음이 없는 경우에만 성립하는 동차 미분방정식이다.

# 8. 왜 $K$가 중요한가?

잡음이 없고 $A,H,K$가 시간에 따라 변하지 않는다고 가정하면,

$$
\dot{\varepsilon}=(A-KH)\varepsilon
$$

이다.

이 미분방정식의 해는

$$
\varepsilon(t)=e^{(A-KH)t}\varepsilon(0)
$$

이다.

따라서 $A-KH$의 모든 고윳값의 실수부가 음수가 되도록 $K$를 선택하면,

$$
\lim_{t\to\infty}\varepsilon(t)=0
$$

이 된다.

즉, 추정값이 실제 상태에 수렴하게 된다.

그러나 실제 시스템에서는 잡음이 존재한다.

$$
\dot{\varepsilon}
=\underbrace{(A-KH)\varepsilon}_{\text{오차의 동역학}}
+\underbrace{\omega}_{\text{시스템 잡음}}
-\underbrace{Kv}_{\text{관측 잡음의 영향}}
$$

이 식에서 중요한 사실을 발견할 수 있다.

$K$를 크게 설정하면 관측 잔차가 추정 상태에 강하게 반영되지만, 동시에 관측 잡음 $v$의 영향도 커질 수 있다.

그렇다고 $K=0$으로 설정하면,

$$
\dot{\varepsilon}=A\varepsilon+\omega
$$

가 되어 관측정보가 전혀 반영되지 않는다.

따라서 적절한 $K$를 결정해야 한다.

# 9. 칼만 필터의 핵심: 통계학적으로 최적인 $K$

칼만 필터는 상태 추정기의 이득 $K$를 추정 오차의 평균제곱을 최소화하도록 결정하는 방법이다.

$$
\varepsilon=x-\hat{x}
$$

이므로 목적함수는

$$
E\left[\|x-\hat{x}\|^2\right]
$$

이다.

불편추정을 가정하면 추정 오차의 공분산은

$$
P=E\left[(x-\hat{x})(x-\hat{x})^T\right]
$$

이며,

$$
E\left[\|x-\hat{x}\|^2\right]
=\text{tr}(P)
$$

이다.

따라서 $K$를 결정하는 문제는 본질적으로 추정 오차의 공분산을 최소화하는 통계적 최적화 문제이다.

이산시간 칼만 필터에서는 다음과 같은 해를 얻는다.

$$
\boxed{
K=PH^T(HPH^T+R)^{-1}
}
$$

여기서 $P$는 관측값을 반영하기 전의 상태 예측 오차 공분산이다.

이는 다변량 선형회귀의 회귀계수와 같은 구조를 갖는다.

$$
K
=
\underbrace{\text{Cov}(\varepsilon,\;y-\hat y)}_{\text{추정 오차와 관측 잔차의 공분산}}
\underbrace{\text{Var}(y-\hat y)^{-1}}_{\text{관측 잔차의 공분산 역행렬}}
$$

즉, 관측 잔차를 설명변수로 이용하여 직접 관측할 수 없는 상태 추정 오차를 추정하는 것이다.

단, 원문과 같은 연속시간 시스템을 엄밀한 확률미분방정식으로 구성한 Kalman–Bucy 필터에서는 이득 공식이

$$
K=PH^TR^{-1}
$$

로 달라진다.

결국 칼만 필터의 이해는 다음 세 단계로 구분할 수 있다.

1. **상태공간모형:** 실제 시스템의 변화 과정과 관측 과정을 수학적으로 정의한다.
2. **상태 관측기:** 관측 잔차를 이용하여 실제 상태에 대한 추정값을 보정한다.
3. **칼만 필터:** 추정 오차의 공분산을 최소화하는 통계적 기준으로 보정 이득 $K$를 결정한다.

특히 통계학적 관점에서는 칼만 필터를 **시간에 따라 재귀적으로 수행되는 최소평균제곱오차 추정(MMSE estimation)** 으로 이해하는 것이 핵심이다. 선형·가우시안 모형에서는 조건부기댓값을 계산하는 재귀적 추정 알고리즘이며, 가우시안 가정 없이도 적절한 2차 적률 및 비상관 조건 아래 최적 선형 추정기로 해석할 수 있다.