# 선형대수학 00 — 물리적 벡터와 기하학적 벡터

이 장에서는 벡터를 처음부터 추상적인 대수구조로 정의하지 않는다. 변위, 속도, 힘과 같이 크기와 방향을 갖는 물리량을 기하학적 화살표로 나타내고, 그 화살표를 어떻게 합성하고 계산하는지를 다룬다. 이후 좌표 표현을 도입하여 기하학적 관계를 수식으로 유도한다.

별도의 언급이 없으면 평평한 유클리드 평면 또는 3차원 유클리드 공간을 가정한다. 좌표 계산에는 서로 직교하는 단위 길이의 좌표축을 사용하고, 3차원에서는 오른손 좌표계를 사용한다. 벡터는 $\mathbf v$ 또는 $\overrightarrow{AB}$, 크기는 $\|\mathbf v\|$, 스칼라 성분은 $v_x,v_y,v_z$와 같이 표기한다.

## 1. 물리적 벡터의 개념

### 1.1. 스칼라와 벡터

**정의.** 스칼라(scalar)는 방향 없이 수치로 표현되는 양이다. 물리량을 나타낼 때에는 수치와 단위를 함께 지정한다. 반면 이 장에서 다루는 기하학적 벡터(geometric vector)는 크기(magnitude)와 방향(direction)을 갖는 양을 나타낸다.

| 스칼라량 | 벡터량 |
|---|---|
| 시간 $5\,\mathrm s$ | 변위 동쪽 $5\,\mathrm m$ |
| 질량 $2\,\mathrm{kg}$ | 속도 북쪽 $2\,\mathrm{m/s}$ |
| 속력 $3\,\mathrm{m/s}$ | 가속도 아래쪽 $3\,\mathrm{m/s^2}$ |
| 에너지 $10\,\mathrm J$ | 힘 오른쪽 $10\,\mathrm N$ |

스칼라에 음수가 나타날 수 있으므로 스칼라라는 말이 반드시 양수를 의미하지는 않는다. 반대로 벡터의 **크기**는 항상 음이 아닌 스칼라다.

**예제 1.1.** 두 선박이 각각 동쪽으로 $4\,\mathrm{m/s}$, 북쪽으로 $4\,\mathrm{m/s}$의 속도로 움직인다고 하자. 두 선박의 속력은 같지만 속도벡터는 다르다. 동일한 시간 동안 움직여도 최종 위치가 달라지기 때문이다.

### 1.2. 유향선분과 자유벡터

점 $A$에서 점 $B$를 향하는 화살표를 유향선분(directed line segment) $\overrightarrow{AB}$로 나타낸다. $A$는 시점(tail), $B$는 종점(head)이다.

$$
A\xrightarrow{\quad\overrightarrow{AB}\quad}B
$$

화살표의 길이는 크기를, 화살촉은 방향을 나타낸다. 그림에서 화살표의 길이는 물리량의 크기에 비례하도록 적절한 축척을 사용한다. 힘 $10\,\mathrm N$의 화살표를 실제로 $10\,\mathrm m$ 길이로 그릴 필요는 없다.

**정의.** 자유벡터(free vector)는 화살표가 공간의 어느 위치에 놓여 있는지와 무관하게 크기와 방향으로 결정되는 벡터다. 영벡터가 아닌 두 유향선분은 한 화살표를 회전시키거나 길이를 바꾸지 않고 평행이동하여 다른 화살표와 일치시킬 수 있을 때 같은 자유벡터를 나타낸다.

$$
\overrightarrow{AB}=\overrightarrow{CD}
\quad\Longleftrightarrow\quad
\text{두 화살표의 크기와 방향이 동일하다.}
$$

단, 시작점과 끝점이 일치하는 유향선분은 모두 영벡터를 나타낸다.

**예제 1.2.** 한 사람이 동쪽으로 $3\,\mathrm m$ 이동하고, 다른 사람이 먼 장소에서 동쪽으로 $3\,\mathrm m$ 이동한 경우 두 변위는 같은 자유벡터다. 두 사람이 서 있던 원래 위치는 다르지만 이동량과 방향은 같다.

물리학에서는 화살표의 작용점을 없앨 수 없는 경우도 있다. 예를 들어 같은 크기와 방향의 힘을 문 손잡이와 경첩 가까이에 각각 가하면 회전 효과가 달라진다. 힘벡터 자체는 같아도 작용점과 회전축의 위치가 다르므로 물리적 효과까지 같다고 결론지을 수 없다. 이 문제는 5.5절에서 토크로 계산한다.

### 1.3. 위치벡터, 변위벡터, 이동거리

공간에 기준점 $O$를 정하면 점 $A$의 위치를 $\mathbf r_A=\overrightarrow{OA}$로 나타낼 수 있다. 이를 위치벡터(position vector)라 한다.

$$
O\xrightarrow{\mathbf r_A}A,
\qquad
A\xrightarrow{\Delta\mathbf r}B,
\qquad
\Delta\mathbf r=\overrightarrow{AB}.
$$

점은 위치 자체를 나타내고, 위치벡터는 선택한 원점에서 그 점으로 향하는 변위를 나타낸다. 따라서 원점을 변경하면 동일한 점의 위치벡터가 달라질 수 있다. 그러나 두 점 사이의 변위는 원점의 선택과 무관하다. 이 사실은 3.2절에서 좌표로 확인한다.

이동거리(distance traveled)는 실제 경로의 길이이고, 변위(displacement)는 처음 위치에서 마지막 위치로 향하는 화살표다. 경로가 여러 직선 구간으로 이루어지면 각 구간의 길이를 더하여 이동거리를 구한다.

**예제 1.3.** 사람이 동쪽으로 $3\,\mathrm m$, 북쪽으로 $4\,\mathrm m$를 이동하였다면 총 이동거리는

$$
L=3+4=7\,\mathrm m
$$

이다. 반면 최종 변위의 크기는 직각삼각형의 빗변 길이이므로

$$
\|\Delta\mathbf r\|=\sqrt{3^2+4^2}=5\,\mathrm m
$$

이다. 방향은 동쪽에서 북쪽으로 $\tan^{-1}(4/3)\approx53.13^\circ$이다. 출발점으로 되돌아오면 이동거리는 양수일 수 있지만 최종 변위는 영벡터다.

### 1.4. 영벡터, 반대 방향, 평행과 수직

- **영벡터** $\mathbf0$는 크기가 0인 벡터다. 특정한 방향을 갖지 않는다.
- **반대벡터** $-\mathbf v$는 $\mathbf v\ne\mathbf0$과 크기가 같고 방향이 반대인 벡터다. $-\mathbf0=\mathbf0$으로 둔다.
- 영벡터가 아닌 두 벡터가 같은 방향 또는 반대 방향이면 평행(parallel)이라고 한다.
- 두 비영벡터 사이의 작은 각이 $90^\circ$이면 서로 수직(perpendicular)이라고 한다.

두 벡터의 방향을 비교할 때에는 시작점을 일치시키도록 평행이동한 뒤 사이각 $\theta\in[0,\pi]$를 측정한다. 영벡터와의 사이각은 정의하지 않는다.

## 2. 화살표의 기하학적 연산

이 절에서는 좌표를 도입하기 전에 화살표의 연산을 기하학적으로 정의한다. 같은 종류의 물리량을 공통 단위와 동일한 좌표계에서 합성한다고 가정한다.

### 2.1. 벡터 덧셈 — 삼각형법칙

**정의.** 두 벡터 $\mathbf u,\mathbf v$를 합할 때, $\mathbf u$의 종점에 $\mathbf v$의 시점이 오도록 두 번째 화살표를 평행이동한다. 첫 번째 화살표의 시점에서 두 번째 화살표의 종점으로 향하는 화살표를 합벡터(resultant) $\mathbf u+\mathbf v$로 정의한다.

$$
A\xrightarrow{\mathbf u}B\xrightarrow{\mathbf v}C,
\qquad
A\xrightarrow{\mathbf u+\mathbf v}C.
$$

즉,

$$
\boxed{\overrightarrow{AB}+\overrightarrow{BC}=\overrightarrow{AC}}
$$

이다. 이를 삼각형법칙(triangle law 또는 head-to-tail rule)이라 한다. 여러 변위에 순서대로 적용하면 첫 이동의 출발점과 마지막 이동의 도착점을 연결하는 화살표가 전체 변위다.

$$
\overrightarrow{A_0A_1}+\overrightarrow{A_1A_2}+\cdots+\overrightarrow{A_{k-1}A_k}
=\overrightarrow{A_0A_k}.
$$

**예제 2.1.** 동쪽으로 $6\,\mathrm m$ 이동한 후 서쪽으로 $2\,\mathrm m$를 이동하면 두 번째 화살표는 첫 번째 화살표와 반대 방향이다. 전체 변위는 동쪽 $4\,\mathrm m$이며 실제 이동거리는 $8\,\mathrm m$이다.

### 2.2. 벡터 덧셈 — 평행사변형법칙

두 비평행 벡터 $\mathbf u,\mathbf v$의 시작점을 $O$에 일치시킨다. $\mathbf u=\overrightarrow{OA}$, $\mathbf v=\overrightarrow{OB}$라고 하고, 다음 조건을 만족하는 평행사변형 $OACB$를 그린다.

$$
\overrightarrow{AC}=\overrightarrow{OB}=\mathbf v,
\qquad
\overrightarrow{BC}=\overrightarrow{OA}=\mathbf u.
$$

```mermaid
flowchart LR
  O((O)) -->|u| A((A))
  O -->|v| B((B))
  A -->|v| C((C))
  B -->|u| C
  O -->|u + v| C
```

위 도식은 화살표 사이의 관계를 나타내며, 실제 각도나 길이에 비례해 그린 그림은 아니다.

삼각형법칙으로부터

$$
\begin{aligned}
\overrightarrow{OC}&=\overrightarrow{OA}+\overrightarrow{AC}=\mathbf u+\mathbf v,\\
\overrightarrow{OC}&=\overrightarrow{OB}+\overrightarrow{BC}=\mathbf v+\mathbf u.
\end{aligned}
$$

따라서 평행사변형의 시작점 $O$에서 맞은편 꼭짓점 $C$로 향하는 대각선이 합벡터다. 이로부터 두 자유벡터의 덧셈 순서가 결과를 바꾸지 않는다는 사실도 기하학적으로 확인할 수 있다. 평행한 두 벡터에서는 평행사변형이 퇴화하며, 직선 위에서 방향을 고려하여 길이를 더하거나 빼면 된다.

**정리 2.1 (합벡터의 크기).** 두 비영벡터의 크기가 각각 $U,V$이고 사이각이 $\theta$라면

$$
\boxed{\|\mathbf u+\mathbf v\|^2=U^2+V^2+2UV\cos\theta.}
$$

**유도.** 두 화살표를 삼각형법칙에 따라 이어 붙인다. 이때 첫 번째 화살표의 반대 방향과 두 번째 화살표 사이의 각은 $\pi-\theta$다. 코사인 법칙을 적용하면

$$
\begin{aligned}
\|\mathbf u+\mathbf v\|^2&=U^2+V^2-2UV\cos(\pi-\theta)\\
&=U^2+V^2+2UV\cos\theta.
\end{aligned}
$$

평행한 경우에도 $\cos0=1$, $\cos\pi=-1$을 대입하면 각각 $(U+V)^2,(U-V)^2$가 된다. $\square$

**예제 2.2 (두 힘의 합성).** 같은 점에 크기 $6\,\mathrm N$인 힘과 $8\,\mathrm N$인 힘이 작용하고, 서로 $60^\circ$를 이룬다고 하자. 합력의 크기는

$$
F_R=\sqrt{6^2+8^2+2(6)(8)\cos60^\circ}=\sqrt{148}=2\sqrt{37}\,\mathrm N.
$$

따라서 $F_R\approx12.17\,\mathrm N$이다. 두 힘의 크기를 단순히 더한 $14\,\mathrm N$과 다르다. 방향은 3.3절의 좌표 성분을 이용해 구할 수 있다.

### 2.3. 벡터 뺄셈

**정의.** $\mathbf u-\mathbf v=\mathbf u+(-\mathbf v)$이다. 기하학적으로 두 화살표의 시작점을 일치시키면 $\mathbf v$의 종점에서 $\mathbf u$의 종점으로 향하는 화살표가 $\mathbf u-\mathbf v$다.

$$
\mathbf u=\overrightarrow{OA},\quad \mathbf v=\overrightarrow{OB}
\quad\Longrightarrow\quad
\boxed{\mathbf u-\mathbf v=\overrightarrow{BA}}.
$$

실제로 $\overrightarrow{OB}+\overrightarrow{BA}=\overrightarrow{OA}$이므로 $\overrightarrow{BA}$는 $\mathbf v$에 더하여 $\mathbf u$를 만드는 변위다.

**정리 2.2 (차벡터의 크기).** 위 두 화살표 사이각이 $\theta$이면

$$
\|\mathbf u-\mathbf v\|^2=U^2+V^2-2UV\cos\theta.
$$

**유도.** 삼각형 $OAB$의 세 변 길이는 $U,V,\|\overrightarrow{BA}\|$이다. $O$에서의 각이 $\theta$이므로 코사인 법칙을 적용하면 된다. $\square$

**예제 2.3.** 원점에서 동쪽으로 $3\,\mathrm m$에 있는 물체 $A$와 북쪽으로 $4\,\mathrm m$에 있는 물체 $B$를 생각하자. $B$에서 $A$를 바라보는 변위는 $\mathbf r_A-\mathbf r_B$이며 동쪽 성분 $3\,\mathrm m$, 남쪽 성분 $4\,\mathrm m$를 갖는다. 두 물체 사이 거리는 $5\,\mathrm m$이다.

### 2.4. 스칼라배 — 화살표의 확대, 축소 및 반전

**정의.** 벡터 $\mathbf v$와 무차원 실수 $k$에 대해 $k\mathbf v$는 다음과 같이 정의한다.

| 조건 | 크기 | 방향 |
|---|---|---|
| $k>0$, $\mathbf v\ne\mathbf0$ | $k\|\mathbf v\|$ | 원래 방향과 동일 |
| $k<0$, $\mathbf v\ne\mathbf0$ | $-k\|\mathbf v\|$ | 원래 방향과 반대 |
| $k=0$ 또는 $\mathbf v=\mathbf0$ | $0$ | 방향 없음 |

따라서 모든 경우에

$$
\boxed{\|k\mathbf v\|=|k|\|\mathbf v\|}
$$

이다. $k=-1$이면 반대벡터, $k=0$이면 영벡터를 얻는다. 같은 방향의 화살표를 $k$가 양의 정수일 때 $k$번 이어 붙이는 것이 스칼라배의 가장 단순한 기하학적 해석이다.

단위가 있는 스칼라와 물리적 벡터의 곱도 응용에서 사용된다. 예를 들어 양의 질량 $m$과 가속도 $\mathbf a$의 곱 $m\mathbf a$는 힘이며, 물리 단위도 $\mathrm{kg\,m/s^2}=\mathrm N$으로 변한다. 이때의 물리적 곱은 같은 단위의 벡터만 확대하는 무차원 스칼라배와 구별한다.

**예제 2.4.** 동쪽 $4\,\mathrm{m/s}$의 속도벡터를 $\mathbf v$라고 하면, $\frac12\mathbf v$는 동쪽 $2\,\mathrm{m/s}$, $-2\mathbf v$는 서쪽 $8\,\mathrm{m/s}$를 나타낸다.

### 2.5. 합성 및 분해

여러 화살표에 스칼라배를 적용한 뒤 합하는 연산을 선형결합(linear combination)이라 한다.

$$
\mathbf r=c_1\mathbf v_1+\cdots+c_k\mathbf v_k.
$$

기하학적으로는 각 화살표의 크기와 방향을 조정한 다음 순차적으로 이어 붙이는 것이다. 반대로 하나의 화살표를 여러 방향의 화살표 합으로 나타내는 것을 분해(resolution)라 한다. 예를 들어 비스듬한 힘을 수평 방향과 수직 방향의 힘으로 분해할 수 있다. 분해 방향을 선택하는 방식에 따라 성분 값이 달라진다.

선형결합을 모두 모은 집합, 선형독립, 기저, 차원 등은 이 장에서 다루지 않는다. 이러한 개념은 01장의 추상적 벡터공간에서 정의한다.

## 3. 화살표의 좌표 표현

### 3.1. 직교좌표계와 단위벡터

화살표를 그림만으로 계산하기는 어렵다. 따라서 원점과 기준 방향을 정하고 화살표를 각 좌표축 방향의 성분으로 분해한다.

평면에서는 양의 $x$축 방향의 길이 1인 화살표를 $\mathbf i$, 양의 $y$축 방향의 길이 1인 화살표를 $\mathbf j$라 한다. 공간에서는 $\mathbf k$를 양의 $z$축 방향의 길이 1인 화살표로 추가한다. $\mathbf i,\mathbf j,\mathbf k$는 서로 수직이다.

$$
\begin{aligned}
\mathbf i&=(1,0,0),& \mathbf j&=(0,1,0),& \mathbf k&=(0,0,1).
\end{aligned}
$$

**정의.** 길이가 1인 벡터를 단위벡터(unit vector)라 한다. 비영벡터 $\mathbf v$와 같은 방향의 단위벡터는

$$
\hat{\mathbf v}=\frac{\mathbf v}{\|\mathbf v\|}
$$

이다. 실제로 스칼라배의 크기 공식에 의해 $\|\hat{\mathbf v}\|=1$이다. 따라서 $\mathbf v=\|\mathbf v\|\hat{\mathbf v}$는 벡터를 크기와 방향으로 분리한 식이다. 영벡터는 분모가 0이므로 정규화할 수 없다.

### 3.2. 위치벡터와 변위의 성분

평면에서 원점이 $O$이고 점 $A$의 좌표가 $(a_x,a_y)$이면, 원점에서 수평 방향으로 $a_x$, 수직 방향으로 $a_y$만큼 이동하여 $A$에 도달한다. 따라서

$$
\mathbf r_A=a_x\mathbf i+a_y\mathbf j=(a_x,a_y).
$$

변위 $\overrightarrow{AB}$는 삼각형법칙에서 $\overrightarrow{OA}+\overrightarrow{AB}=\overrightarrow{OB}$을 만족한다. 그러므로

$$
\begin{aligned}
\overrightarrow{AB}&=\mathbf r_B-\mathbf r_A\\
&=(b_x-a_x)\mathbf i+(b_y-a_y)\mathbf j\\
&=(b_x-a_x,b_y-a_y).
\end{aligned}
$$

공간에서는 $z$축 성분까지 포함하여

$$
\overrightarrow{AB}=(b_x-a_x,b_y-a_y,b_z-a_z)
$$

를 얻는다. 성분 순서와 기준 좌표계를 명시하면 두 화살표의 크기와 방향을 완전히 결정할 수 있다.

**정리 3.1 (원점에 대한 변위의 불변성).** 좌표축 방향은 유지하고 원점만 기존 원점에서 $\mathbf h$만큼 옮기자. 새 원점에서의 위치벡터를 $\mathbf r'_A,\mathbf r'_B$라고 하면

$$
\mathbf r'_A=\mathbf r_A-\mathbf h,\qquad \mathbf r'_B=\mathbf r_B-\mathbf h.
$$

따라서

$$
\mathbf r'_B-\mathbf r'_A=(\mathbf r_B-\mathbf h)-(\mathbf r_A-\mathbf h)=\mathbf r_B-\mathbf r_A.
$$

원점의 이동은 두 점의 위치 성분을 바꾸지만 두 점 사이 변위 성분은 바꾸지 않는다. $\square$

**예제 3.1.** $A=(1,2)$, $B=(4,6)$, $C=(-2,1)$, $D=(1,5)$이면

$$
\overrightarrow{AB}=(3,4)=\overrightarrow{CD}.
$$

따라서 서로 다른 위치에 그린 두 화살표가 같은 자유벡터임을 좌표로 확인할 수 있다. 또한 원점이 기존 좌표 $(2,1)$로 옮겨져도 $A'=(-1,1)$, $B'=(2,5)$가 되므로 $B'-A'=(3,4)$이다.

### 3.3. 평면벡터의 크기와 방향각

평면에서 $\mathbf v=(v_x,v_y)=v_x\mathbf i+v_y\mathbf j$라고 하자. 수평·수직 성분이 이루는 삼각형은 직각삼각형이므로 피타고라스 정리에 의해

$$
\boxed{\|\mathbf v\|=\sqrt{v_x^2+v_y^2}}.
$$

$\mathbf v\ne\mathbf0$일 때 양의 $x$축에서 반시계 방향으로 잰 방향각을 $\alpha\in[0,2\pi)$라 하면 삼각함수 정의에서

$$
\boxed{v_x=\|\mathbf v\|\cos\alpha,\qquad v_y=\|\mathbf v\|\sin\alpha.}
$$

성분이 음수이면 해당 좌표축의 음의 방향을 가리킨다. 예를 들어 $\alpha$가 제2사분면에 있으면 $v_x<0$, $v_y>0$이다.

좌표로부터 방향각을 계산할 때에는 $\tan\alpha=v_y/v_x$만으로는 사분면을 결정할 수 없다. $\operatorname{atan2}(v_y,v_x)$를 사용하면 두 성분의 부호를 모두 반영할 수 있다. 이 함수가 음의 각을 반환하면 $2\pi$를 더하여 위에서 정한 범위의 각으로 변환한다. 영벡터에는 방향각이 정의되지 않는다.

**예제 3.2 (힘의 분해).** 크기 $10\,\mathrm N$인 힘이 양의 수평축과 $30^\circ$를 이룬다면

$$
\begin{aligned}
F_x&=10\cos30^\circ=5\sqrt3\,\mathrm N,\\
F_y&=10\sin30^\circ=5\,\mathrm N.
\end{aligned}
$$

따라서 $\mathbf F=(5\sqrt3,5)\,\mathrm N$이고 검산하면

$$
\|\mathbf F\|=\sqrt{(5\sqrt3)^2+5^2}=\sqrt{75+25}=10\,\mathrm N.
$$

**예제 3.3 (합력의 방향).** 예제 2.2의 첫 번째 힘을 양의 $x$축 방향, 두 번째 힘을 반시계 방향으로 $60^\circ$에 둔다.

$$
\mathbf F_1=(6,0)\,\mathrm N,\qquad
\mathbf F_2=(8\cos60^\circ,8\sin60^\circ)=(4,4\sqrt3)\,\mathrm N.
$$

수평 이동량과 수직 이동량처럼 같은 방향 성분끼리 합하면

$$
\mathbf F_R=\mathbf F_1+\mathbf F_2=(10,4\sqrt3)\,\mathrm N.
$$

따라서 합력의 크기는 $\sqrt{100+48}=2\sqrt{37}\,\mathrm N$, 방향각은 $\operatorname{atan2}(4\sqrt3,10)\approx34.72^\circ$이다. 삼각형법칙으로 구한 크기와 일치한다.

### 3.4. 공간벡터의 크기와 방향코사인

3차원 공간에서 $\mathbf v=(v_x,v_y,v_z)$라고 하자. 먼저 $xy$평면에 나타난 수평 성분의 길이 $\rho=\sqrt{v_x^2+v_y^2}$를 구한 뒤, 수직 성분 $v_z$와 함께 피타고라스 정리를 적용하면

$$
\|\mathbf v\|^2=\rho^2+v_z^2=v_x^2+v_y^2+v_z^2.
$$

즉,

$$
\boxed{\|\mathbf v\|=\sqrt{v_x^2+v_y^2+v_z^2}}.
$$

비영벡터와 양의 $x,y,z$축이 이루는 각을 각각 $\alpha,\beta,\gamma\in[0,\pi]$라고 하면

$$
\cos\alpha=\frac{v_x}{\|\mathbf v\|},\qquad
\cos\beta=\frac{v_y}{\|\mathbf v\|},\qquad
\cos\gamma=\frac{v_z}{\|\mathbf v\|}.
$$

이들을 방향코사인(direction cosines)이라 한다. 각 성분은 해당 축 방향으로 내린 수선의 부호 있는 길이이므로 이 식들이 성립한다. 따라서

$$
\cos^2\alpha+\cos^2\beta+\cos^2\gamma
=\frac{v_x^2+v_y^2+v_z^2}{\|\mathbf v\|^2}=1.
$$

**예제 3.4.** $\mathbf v=(3,-4,12)$이면 크기는 $\sqrt{9+16+144}=13$이고 단위벡터는

$$
\hat{\mathbf v}=\left(\frac3{13},-\frac4{13},\frac{12}{13}\right).
$$

방향코사인은 $3/13,-4/13,12/13$이며, 세 제곱의 합은 1이다. $\beta$는 코사인이 음수이므로 둔각이다. 이는 화살표가 음의 $y$축 쪽을 향한다는 의미다.

### 3.5. 기하학적 연산과 좌표 계산의 일치

두 변위를 연속적으로 수행할 때 각 축 방향의 전체 이동량은 각 구간의 해당 축 이동량의 합이다. 예를 들어 $A=(a_x,a_y)$, $B=(b_x,b_y)$, $C=(c_x,c_y)$이면

$$
\begin{aligned}
\overrightarrow{AB}+\overrightarrow{BC}
&=((b_x-a_x)+(c_x-b_x),\;(b_y-a_y)+(c_y-b_y))\\
&=(c_x-a_x,c_y-a_y)\\
&=\overrightarrow{AC}.
\end{aligned}
$$

따라서 기하학적으로 정의한 삼각형법칙을 좌표로 계산하면 다음과 같은 성분별 연산이 된다.

$$
\begin{aligned}
\mathbf u+\mathbf v&=(u_x+v_x,u_y+v_y,u_z+v_z),\\
\mathbf u-\mathbf v&=(u_x-v_x,u_y-v_y,u_z-v_z),\\
k\mathbf v&=(kv_x,kv_y,kv_z).
\end{aligned}
$$

마지막 식은 화살표를 $|k|$배 확대 또는 축소하면 각 축 방향 성분도 $|k|$배가 되며, $k<0$이면 방향 반전으로 모든 성분의 부호가 바뀐다는 점에서 성립한다. $k=0$일 때에는 모든 성분이 0이다.

이 식들은 기하학적 화살표를 좌표로 계산하는 공식이다. 덧셈과 스칼라배의 전체 공리 및 대수적 성질은 01장에서 별도로 증명한다.

### 3.6. 좌표축이 바뀌면 성분도 바뀐다

같은 화살표를 다른 방향의 좌표축으로 표현해도 그 물리적 크기와 방향 자체는 달라지지 않는다. 평면에서 기존 $x,y$축을 반시계 방향으로 $\phi$만큼 회전한 새 좌표축 $x',y'$를 생각하자. 새 축 방향의 단위벡터는 기존 좌표에서

$$
\mathbf i'=(\cos\phi,\sin\phi),\qquad
\mathbf j'=(-\sin\phi,\cos\phi)
$$

이다. 같은 화살표의 성분이 기존 좌표에서 $(v_x,v_y)$, 새 좌표에서 $(v'_x,v'_y)$라면

$$
\begin{aligned}
v_x&=v'_x\cos\phi-v'_y\sin\phi,\\
v_y&=v'_x\sin\phi+v'_y\cos\phi.
\end{aligned}
$$

두 식을 적절히 더하여 새 성분을 구하면

$$
\begin{aligned}
v'_x&=v_x\cos\phi+v_y\sin\phi,\\
v'_y&=-v_x\sin\phi+v_y\cos\phi.
\end{aligned}
$$

실제로 제곱하여 더하면 교차항이 서로 소거되고

$$
(v'_x)^2+(v'_y)^2=(\cos^2\phi+\sin^2\phi)(v_x^2+v_y^2)=v_x^2+v_y^2
$$

이므로 같은 화살표의 크기는 바뀌지 않는다.

**예제 3.5.** 기존 좌표에서 $\mathbf v=(3,4)\,\mathrm m$이고 새 축을 $90^\circ$ 회전하면 새 성분은 $(4,-3)\,\mathrm m$이다. 두 표현의 크기는 모두 5 m이다. 좌표벡터의 숫자 목록과 그것이 나타내는 기하학적 화살표가 개념상 다르다는 사실을 보여 준다. 일반적인 기저변환은 01장 이후에 다룬다.

### 3.7. 물리적 응용 — 속도벡터와 상대속도

시간 $t$에 물체의 위치벡터가 $\mathbf r(t)$라면 구간 $[t_1,t_2]$에서 변위와 평균속도는

$$
\Delta\mathbf r=\mathbf r(t_2)-\mathbf r(t_1),\qquad
\bar{\mathbf v}=\frac{\Delta\mathbf r}{t_2-t_1}\quad(t_2>t_1)
$$

이다. 위치가 미분 가능하면 순간속도와 가속도는

$$
\mathbf v(t)=\frac{d\mathbf r(t)}{dt},\qquad
\mathbf a(t)=\frac{d\mathbf v(t)}{dt}
$$

이다. 벡터의 미분은 각 좌표 성분을 미분한다. 순간속력은 $\|\mathbf v(t)\|$이며 방향을 포함하지 않는다.

**예제 3.6 (해류를 받는 선박).** 동쪽을 $x$축, 북쪽을 $y$축으로 잡는다. 물에 대한 선박의 속도가 북쪽 $4\,\mathrm{m/s}$이고 지면에 대한 해류의 속도가 동쪽 $3\,\mathrm{m/s}$라고 하자. 두 속도가 일정한 경우 지면에 대한 선박의 속도는

$$
\mathbf v_{\text{선박/지면}}=\mathbf v_{\text{선박/물}}+\mathbf v_{\text{물/지면}}=(0,4)+(3,0)=(3,4)\,\mathrm{m/s}.
$$

속력은 $5\,\mathrm{m/s}$, 동쪽 기준 방향각은 $\tan^{-1}(4/3)\approx53.13^\circ$이다. 20초 동안의 변위는 $(60,80)\,\mathrm m$이며 크기는 $100\,\mathrm m$이다.

이 합성은 선박의 물에 대한 위치와 물의 지면에 대한 위치를 합한 위치관계를 시간 미분한 식이다. 여기서는 국소적인 평면과 일정한 해류를 가정한다.

### 3.8. $n$차원 좌표로의 일반화

평면과 공간의 좌표 표현을 일반화하면 $\mathbb R^n$의 원소 $\mathbf v=(v_1,\ldots,v_n)$를 얻는다. 이는 $n$개의 실수 성분으로 구성되며, 성분별 덧셈과 스칼라배를 사용한다. 다만 $n>3$에서는 물리적인 3차원 공간 속 화살표로 직접 그릴 수 없다.

예를 들어 수온, 기압, 풍속 성분을 $(T,p,u_x,u_y)$로 구성하면 4차원 관측벡터가 된다. 서로 다른 단위를 갖는 변수들을 모은 자료벡터는 물리적 변위벡터와 개념이 다르다. 각 성분의 제곱합을 계산해도 물리적인 길이가 자동으로 정의되는 것은 아니다. 필요에 따라 단위 변환, 표준화 또는 물리적으로 의미 있는 거리 구조를 선택해야 한다.

이 장의 이후 계산은 주로 2차원 및 3차원에 집중한다. 01장에서 일반 벡터공간을 정의하고, 04장에서 길이와 각도의 추상적 구조를 다룬다.

## 4. 내적 — 방향에 따른 성분의 측정

### 4.1. 기하학적 정의와 의미

크기 $U=\|\mathbf u\|$, $V=\|\mathbf v\|$인 두 비영벡터가 사이각 $\theta\in[0,\pi]$를 이룰 때, 두 벡터의 내적(dot product, scalar product)을

$$
\boxed{\mathbf u\cdot\mathbf v=UV\cos\theta}
$$

로 정의한다. 영벡터가 포함되면 내적은 0으로 정의한다. 내적의 계산 결과는 화살표가 아니라 스칼라다. 영벡터를 제외한 경우 다음과 같은 기하학적 의미가 있다.

| 사이각 | 내적 부호 | 의미 |
|---|---|---|
| $0\le\theta<\pi/2$ | 양수 | 서로 같은 쪽 방향의 성분을 가짐 |
| $\theta=\pi/2$ | 0 | 수직 |
| $\pi/2<\theta\le\pi$ | 음수 | 서로 반대쪽 방향의 성분을 가짐 |

내적은 두 화살표의 방향 일치 정도뿐 아니라 양쪽 크기에도 의존한다. 방향만 비교하려면 두 벡터의 크기로 나눈 $\cos\theta$를 사용한다.

### 4.2. 내적의 좌표 계산 — 코사인 법칙에서 유도

**정리 4.1.** 3차원 직교좌표계에서

$$
\mathbf u=(u_x,u_y,u_z),\qquad \mathbf v=(v_x,v_y,v_z)
$$

라 하면

$$
\boxed{\mathbf u\cdot\mathbf v=u_xv_x+u_yv_y+u_zv_z.}
$$

**증명.** 두 화살표의 시작점을 일치시킨다. 정리 2.2의 코사인 법칙에 의해

$$
\|\mathbf u-\mathbf v\|^2=\|\mathbf u\|^2+\|\mathbf v\|^2-2\|\mathbf u\|\|\mathbf v\|\cos\theta.
$$

동일한 차벡터의 크기를 직교좌표에서 계산하면

$$
\begin{aligned}
\|\mathbf u-\mathbf v\|^2
&=(u_x-v_x)^2+(u_y-v_y)^2+(u_z-v_z)^2\\
&=u_x^2+u_y^2+u_z^2+v_x^2+v_y^2+v_z^2\\
&\quad-2(u_xv_x+u_yv_y+u_zv_z)\\
&=\|\mathbf u\|^2+\|\mathbf v\|^2-2(u_xv_x+u_yv_y+u_zv_z).
\end{aligned}
$$

두 식을 비교하면

$$
\|\mathbf u\|\|\mathbf v\|\cos\theta=u_xv_x+u_yv_y+u_zv_z.
$$

왼쪽은 내적의 기하학적 정의다. 영벡터가 포함되는 경우에도 양변이 0이므로 식은 성립한다. 2차원에서는 $z$성분을 0으로 두면 된다. $\square$

또한 자기 자신과의 내적은 $\mathbf v\cdot\mathbf v=\|\mathbf v\|^2$이다. 내적의 대칭성과 선형성은 성분 공식에서 확인할 수 있으며 일반적 공리와 증명은 04장에서 소개한다.

### 4.3. 사이각 및 수직성 계산

비영벡터의 경우 내적의 정의를 변형하면

$$
\boxed{\cos\theta=\frac{\mathbf u\cdot\mathbf v}{\|\mathbf u\|\|\mathbf v\|},\qquad
\theta=\arccos\left(\frac{\mathbf u\cdot\mathbf v}{\|\mathbf u\|\|\mathbf v\|}\right).}
$$

특히 $\mathbf u,\mathbf v\ne\mathbf0$에 대해

$$
\mathbf u\perp\mathbf v\quad\Longleftrightarrow\quad\cos\theta=0
\quad\Longleftrightarrow\quad\mathbf u\cdot\mathbf v=0.
$$

영벡터도 내적이 0이므로 대수적으로 모든 벡터와 직교한다고 말할 수 있지만, 영벡터에 대해 $90^\circ$의 실제 방향각을 지정하는 것은 아니다.

**예제 4.1.** $\mathbf u=(1,2,2)$, $\mathbf v=(2,-1,2)$이면

$$
\begin{aligned}
\mathbf u\cdot\mathbf v&=1(2)+2(-1)+2(2)=4,\\
\|\mathbf u\|&=\sqrt{1+4+4}=3,\\
\|\mathbf v\|&=\sqrt{4+1+4}=3.
\end{aligned}
$$

따라서 $\cos\theta=4/9$이고 $\theta=\arccos(4/9)\approx63.61^\circ$이다.

**예제 4.2.** $\mathbf u=(2,1)$, $\mathbf v=(-1,2)$이면 $\mathbf u\cdot\mathbf v=-2+2=0$이다. 두 화살표 모두 길이가 $\sqrt5>0$이므로 사이각은 $90^\circ$이다.

### 4.4. 스칼라 투영과 벡터 정사영

$\mathbf v\ne\mathbf0$일 때 $\mathbf u$를 $\mathbf v$ 방향으로 내린 수선의 발을 생각하자. 화살표의 시작점을 공통 원점 $O$에 놓고, $\mathbf u$의 종점을 $U$, $\mathbf v$가 놓인 직선에 내린 수선의 발을 $P$라 한다.

$$
\mathbf u=\overrightarrow{OU}=\overrightarrow{OP}+\overrightarrow{PU}.
$$

여기서 $\overrightarrow{OP}$가 $\mathbf v$ 방향 성분이고, $\overrightarrow{PU}$가 그 방향에 수직인 나머지 성분이다. $P$가 $O$에서 $\mathbf v$와 반대 방향에 있으면 부호 있는 방향 성분은 음수다.

**정의 및 유도.** $\hat{\mathbf v}=\mathbf v/\|\mathbf v\|$이라 하자. $\mathbf u$의 $\mathbf v$ 방향으로의 부호 있는 스칼라 투영(scalar projection)은

$$
\operatorname{comp}_{\mathbf v}\mathbf u=\|\mathbf u\|\cos\theta=\frac{\mathbf u\cdot\mathbf v}{\|\mathbf v\|}.
$$

이 스칼라에 해당 방향의 단위벡터를 곱하면 벡터 정사영(vector projection)을 얻는다.

$$
\boxed{\operatorname{proj}_{\mathbf v}\mathbf u
=\left(\frac{\mathbf u\cdot\mathbf v}{\|\mathbf v\|}\right)\hat{\mathbf v}
=\frac{\mathbf u\cdot\mathbf v}{\|\mathbf v\|^2}\mathbf v.}
$$

영벡터 $\mathbf u$의 투영은 0으로 두며 공식도 동일하다. 기준 방향 $\mathbf v$가 영벡터이면 이 공식은 적용할 수 없다.

정사영을 $\mathbf p$, 수직 성분을 $\mathbf r=\mathbf u-\mathbf p$라 하면

$$
\mathbf r\cdot\mathbf v=\mathbf u\cdot\mathbf v-\frac{\mathbf u\cdot\mathbf v}{\|\mathbf v\|^2}(\mathbf v\cdot\mathbf v)=0.
$$

따라서 실제로 두 성분은 직교하고 피타고라스 정리에 의해

$$
\|\mathbf u\|^2=\|\mathbf p\|^2+\|\mathbf r\|^2.
$$

주의할 점은 $\mathbf u\cdot\mathbf v$ 자체가 투영의 길이는 아니라는 것이다. 내적은 스칼라 투영에 기준벡터의 크기를 곱한 값이고, 단위벡터 $\hat{\mathbf v}$와의 내적만이 부호 있는 스칼라 투영과 같다. 일반 부분공간에 대한 정사영 및 최소제곱의 정리는 04장에서 다룬다.

**예제 4.3.** $\mathbf u=(3,4)$를 $\mathbf v=(2,1)$ 방향으로 분해하자.

$$
\mathbf u\cdot\mathbf v=3(2)+4(1)=10,\qquad \|\mathbf v\|^2=5.
$$

따라서 평행 성분과 수직 성분은

$$
\mathbf p=\frac{10}{5}(2,1)=(4,2),\qquad \mathbf r=(3,4)-(4,2)=(-1,2).
$$

수직성 검산: $\mathbf r\cdot\mathbf v=-2+2=0$. 길이 검산: $\|\mathbf u\|^2=25$, $\|\mathbf p\|^2=20$, $\|\mathbf r\|^2=5$이므로 $25=20+5$이다. 부호 있는 스칼라 투영은 $10/\sqrt5=2\sqrt5$이다.

### 4.5. 물리적 응용 — 일(work)

일정한 힘 $\mathbf F$가 작용하는 물체가 $\Delta\mathbf r$만큼 이동하면 힘이 한 일은

$$
\boxed{W=\mathbf F\cdot\Delta\mathbf r=\|\mathbf F\|\|\Delta\mathbf r\|\cos\theta.}
$$

물체의 이동 방향에 평행한 힘 성분이 $\|\mathbf F\|\cos\theta$이므로 일은 그 성분과 이동 거리의 곱이 된다. 힘의 수직 성분은 그 변위에 대해 일을 하지 않는다. 일의 단위는 $\mathrm{N\,m}=\mathrm J$이며, 벡터가 아니라 스칼라다.

**예제 4.4.** 크기 $20\,\mathrm N$인 일정한 힘이 수평축과 $60^\circ$를 이루고, 물체가 수평으로 $5\,\mathrm m$ 이동한다고 하자.

$$
\mathbf F=(20\cos60^\circ,20\sin60^\circ)=(10,10\sqrt3)\,\mathrm N,\quad
\Delta\mathbf r=(5,0)\,\mathrm m.
$$

따라서

$$
W=10(5)+(10\sqrt3)(0)=50\,\mathrm J.
$$

수평 힘 성분만 일에 기여함을 알 수 있다. 같은 물체에 왼쪽으로 $4\,\mathrm N$의 마찰력이 작용하면 그 마찰력의 일은 $(-4,0)\cdot(5,0)=-20\,\mathrm J$이다.

힘이 위치에 따라 달라지는 경우에는 단순히 한 힘벡터와 총변위를 곱할 수 없고, 일반적으로 경로에 따른 적분 $W=\int_C\mathbf F\cdot d\mathbf r$을 사용한다. 자세한 적분 이론은 이 장의 범위를 벗어난다.

### 4.6. 고차원에서의 계산 공식

$\mathbb R^n$에서는 기하학적 화살표를 직접 그릴 수 없어도 표준내적을 $\mathbf u\cdot\mathbf v=\sum_{i=1}^{n}u_iv_i$로 정의하고, 유클리드 노름을 $\|\mathbf v\|=\sqrt{\sum_i v_i^2}$로 정의할 수 있다. 비영벡터의 각도는 같은 코사인 공식으로 확장한다.

이때 코사인 값이 반드시 $[-1,1]$ 안에 있다는 사실은 Cauchy–Schwarz 부등식에 의해 보장된다. 그 엄밀한 증명과 일반 내적공간 이론은 04장에서 다룬다. 여기서는 계산 공식을 이용하는 데 그친다.

## 5. 가위곱 — 법선방향, 면적, 토크

### 5.1. 가위곱의 기하학적 정의

3차원 오른손 좌표계에서 평행하지 않은 두 비영벡터 $\mathbf u,\mathbf v$는 하나의 평면 방향을 결정한다. 이들이 만드는 평행사변형을 생각하면 밑변 길이는 $\|\mathbf u\|$, 높이는 $\|\mathbf v\|\sin\theta$이다.

**정의.** 가위곱(cross product, vector product) $\mathbf u\times\mathbf v$는 다음을 만족하는 벡터다.

1. 크기는 두 벡터가 만드는 평행사변형의 넓이인 $\|\mathbf u\|\|\mathbf v\|\sin\theta$이다.
2. 방향은 두 벡터가 만드는 평면에 수직이다.
3. 두 법선 중 방향은 오른손법칙으로 정한다. 오른손 손가락을 $\mathbf u$에서 $\mathbf v$ 방향으로 작은 각만큼 감으면 엄지가 가리키는 방향이다.

두 벡터가 평행하거나 영벡터가 포함되면 평행사변형은 퇴화하므로 $\mathbf u\times\mathbf v=\mathbf0$으로 정의한다.

따라서 비영벡터의 경우

$$
\boxed{\|\mathbf u\times\mathbf v\|=\|\mathbf u\|\|\mathbf v\|\sin\theta.}
$$

평행하지 않은 두 화살표는 3차원에서 평면을 정하며, 그 평면의 법선은 서로 반대인 두 방향 중 하나다. 오른손법칙이 두 방향 중 하나를 선택하므로 가위곱은 유일하게 결정된다.

예를 들어 $\mathbf i\times\mathbf j=\mathbf k$, $\mathbf j\times\mathbf i=-\mathbf k$이다. 내적이 스칼라를 반환하는 것과 달리 가위곱은 벡터를 반환한다.

### 5.2. 좌표 계산 공식의 유도 및 검증

**정리 5.1.** $\mathbf u=(u_x,u_y,u_z)$, $\mathbf v=(v_x,v_y,v_z)$에 대해

$$
\boxed{\mathbf u\times\mathbf v=
\begin{pmatrix}
u_yv_z-u_zv_y\\
u_zv_x-u_xv_z\\
u_xv_y-u_yv_x
\end{pmatrix}.}
$$

**증명.** 위 오른쪽의 벡터를 $\mathbf c$라 하자. 이 벡터가 기하학적 정의의 세 조건을 만족하는지 확인한다.

먼저 직교성을 확인한다.

$$
\begin{aligned}
\mathbf u\cdot\mathbf c
&=u_x(u_yv_z-u_zv_y)+u_y(u_zv_x-u_xv_z)+u_z(u_xv_y-u_yv_x)\\
&=u_xu_yv_z-u_xu_zv_y+u_yu_zv_x-u_yu_xv_z+u_zu_xv_y-u_zu_yv_x\\
&=0.
\end{aligned}
$$

같은 방식으로

$$
\begin{aligned}
\mathbf v\cdot\mathbf c
&=v_x(u_yv_z-u_zv_y)+v_y(u_zv_x-u_xv_z)+v_z(u_xv_y-u_yv_x)\\
&=0.
\end{aligned}
$$

따라서 $\mathbf c$는 두 화살표에 동시에 수직이다.

다음으로 크기를 확인한다. $i,j\in\{x,y,z\}$에 대해 성분식의 세 제곱을 전개하면

$$
\begin{aligned}
\|\mathbf c\|^2
&=\sum_{i<j}(u_iv_j-u_jv_i)^2\\
&=\sum_{i<j}(u_i^2v_j^2+u_j^2v_i^2-2u_iu_jv_iv_j)\\
&=\left(\sum_i u_i^2\right)\left(\sum_j v_j^2\right)-\left(\sum_i u_iv_i\right)^2\\
&=\|\mathbf u\|^2\|\mathbf v\|^2-(\mathbf u\cdot\mathbf v)^2.
\end{aligned}
$$

두 벡터가 비영벡터이면 내적의 기하학적 정의를 대입하여

$$
\|\mathbf c\|^2=\|\mathbf u\|^2\|\mathbf v\|^2(1-\cos^2\theta)=\|\mathbf u\|^2\|\mathbf v\|^2\sin^2\theta
$$

를 얻는다. $\sin\theta\ge0$이므로 $\|\mathbf c\|=\|\mathbf u\|\|\mathbf v\|\sin\theta$이다. 평행하거나 영벡터가 포함되는 경우에도 위 제곱합이 0이므로 $\mathbf c=\mathbf0$이다.

마지막으로 방향을 확인한다. $\mathbf c\ne\mathbf0$이며 우선 $c_z=u_xv_y-u_yv_x\ne0$이라고 하자. 양의 $z$축 쪽에서 두 화살표를 $xy$평면에 수직으로 투영하여 바라본다. 투영된 두 화살표의 방향각을 각각 $\alpha,\beta$, 길이를 $U_{xy},V_{xy}$라 하면

$$
\begin{aligned}
c_z&=(U_{xy}\cos\alpha)(V_{xy}\sin\beta)-(U_{xy}\sin\alpha)(V_{xy}\cos\beta)\\
&=U_{xy}V_{xy}\sin(\beta-\alpha).
\end{aligned}
$$

따라서 $c_z>0$이면 양의 $z$축 쪽에서 본 두 화살표의 작은 회전 방향은 반시계 방향이고, $c_z<0$이면 시계 방향이다. 오른손법칙에 따른 법선도 각각 양의 $z$성분과 음의 $z$성분을 갖는다. 이미 $\mathbf c$는 두 벡터에 수직이며 올바른 크기를 가진다는 것을 보였으므로, 이 부호는 두 가능한 법선 중 올바른 방향을 선택한다. $c_z=0$이면 $c_x$ 또는 $c_y$가 0이 아니므로 각각 $yz$평면 또는 $zx$평면에 같은 논리를 적용한다. 오른손 좌표계에서 $(x,y,z)$의 순환 순서는 방향을 보존한다.

따라서 기하학적 정의의 세 조건이 모두 성립하므로 $\mathbf c=\mathbf u\times\mathbf v$이다. $\square$

이 성분 공식은 다음과 같은 행렬식의 형식을 이용하면 기억하기 쉽다.

$$
\mathbf u\times\mathbf v=
\begin{vmatrix}
\mathbf i&\mathbf j&\mathbf k\\
u_x&u_y&u_z\\
v_x&v_y&v_z
\end{vmatrix}.
$$

단, 첫 행에 벡터가 있으므로 보통의 실수값 행렬식 그 자체가 아니라 첫 행을 따라 전개하는 형식적 계산법이다.

### 5.3. 가위곱의 핵심 성질

두 화살표의 순서를 바꾸면 평행사변형의 면적은 유지되지만 오른손 방향은 반대가 된다. 따라서

$$
\mathbf v\times\mathbf u=-(\mathbf u\times\mathbf v),\qquad \mathbf u\times\mathbf u=\mathbf0.
$$

성분 공식을 사용하면 스칼라배 및 분배법칙도 성립함을 확인할 수 있다. 예를 들어 첫 성분에서

$$
[(a\mathbf u)\times\mathbf v]_x=(au_y)v_z-(au_z)v_y=a(u_yv_z-u_zv_y),
$$

다른 성분에도 같은 방식이 적용되므로 $(a\mathbf u)\times\mathbf v=a(\mathbf u\times\mathbf v)$이다. 또한 가위곱에는 일반적으로 결합법칙이 성립하지 않는다. 실제로

$$
(\mathbf i\times\mathbf i)\times\mathbf j=\mathbf0,
\qquad
\mathbf i\times(\mathbf i\times\mathbf j)=\mathbf i\times\mathbf k=-\mathbf j.
$$

이 장에서는 통상적인 3차원 가위곱을 다룬다. 더 높은 차원에서는 두 벡터에 수직인 방향 전체가 일반적으로 여러 차원을 가지므로 단순한 면적과 수직 조건만으로 하나의 법선벡터를 정할 수 없다. 외대수곱 및 특수한 고차원 가위곱 등은 별도의 일반화다. 한국어에서 '외적'이라는 표현은 바깥곱(outer product)을 가리키기도 하므로 여기서는 기호 $\times$와 영문 명칭을 함께 사용한다.

> 참고: 외적(outer product): 두 벡터 $\mathbf u\in\mathbb R^m$, $\mathbf v\in\mathbb R^n$에 대해 $m\times n$ 행렬을 만드는 연산이다. 성분 공식은 $u_iv_j$이며, 기호로는 $\mathbf u\otimes\mathbf v$를 사용한다. 따라서 $u \in \mathbb R^m$, $v \in \mathbb R^n$이면
>
> $$
> \mathbf u\otimes\mathbf v= \mathbf u \mathbf v^\top = 
> \begin{vmatrix}
> u_1v_1 & \cdots & u_1v_n\\
> \vdots & \ddots & \vdots\\
> u_mv_1 & \cdots & u_mv_n
> \end{vmatrix}.
> $$

> 참고: 외적(outer product)과 외대수곱(exterior product)은 서로 다른 개념이다. 외적은 두 벡터를 곱하여 행렬을 만들고, 외대수곱은 두 벡터를 곱하여 2차원 평면 방향을 나타내는 2-벡터를 만든다. 3차원에서는 외대수곱이 가위곱과 동형이지만, 4차원 이상에서는 외대수곱이 여러 차원의 법선 방향을 나타낼 수 있다.
>
> 외대수곱: $\mathbf u\wedge\mathbf v$는 2차원 평면 방향을 나타내는 2-벡터이며, $\mathbf u\wedge\mathbf v=-\mathbf v\wedge\mathbf u$이다. 3차원에서는 $\mathbf u\wedge\mathbf v$와 $\mathbf u\times\mathbf v$가 동형이므로 같은 법선 방향을 나타낸다. 4차원 이상에서는 $\mathbf u\wedge\mathbf v$가 여러 차원의 법선 방향을 나타낼 수 있다.

### 5.4. 기하학적 응용 — 평행사변형과 삼각형의 면적

두 벡터가 만드는 평행사변형의 면적은

$$
S=\|\mathbf u\times\mathbf v\|.
$$

평행사변형은 대각선에 의해 같은 면적의 두 삼각형으로 나뉘므로 같은 두 화살표를 두 변으로 하는 삼각형의 면적은 $S/2$이다.

**예제 5.1.** $\mathbf u=(1,2,0)$, $\mathbf v=(2,0,3)$이면

$$
\begin{aligned}
\mathbf u\times\mathbf v
&=(2(3)-0(0),\;0(2)-1(3),\;1(0)-2(2))\\
&=(6,-3,-4).
\end{aligned}
$$

따라서 평행사변형 넓이는 $\sqrt{6^2+(-3)^2+(-4)^2}=\sqrt{61}$, 삼각형 넓이는 $\sqrt{61}/2$이다. 법선벡터의 수직성도 확인할 수 있다.

$$
(1,2,0)\cdot(6,-3,-4)=0,\qquad (2,0,3)\cdot(6,-3,-4)=0.
$$

### 5.5. 물리적 응용 — 토크(torque)

기준점 $O$에서 힘의 작용점 $P$로 향하는 위치벡터를 $\mathbf r=\overrightarrow{OP}$라 하고 힘벡터를 $\mathbf F$라 하자. 기준점에 대한 토크(힘의 모멘트)는

$$
\boxed{\boldsymbol\tau=\mathbf r\times\mathbf F.}
$$

그 크기는 $\|\boldsymbol\tau\|=\|\mathbf r\|\|\mathbf F\|\sin\theta$이며 방향은 오른손법칙으로 결정된다. 여기서 $\theta$는 위치벡터와 힘 사이의 각이다. $d=\|\mathbf r\|\sin\theta$는 기준점에서 힘의 작용선까지의 수직거리(모멘트팔)이다. 따라서 토크 크기는 $d\|\mathbf F\|$이다.

**예제 5.2.** 수평면에서 회전하는 물체의 회전점을 원점으로 잡는다. $\mathbf r=(0.8,0,0)\,\mathrm m$인 지점에 $\mathbf F=(0,10,0)\,\mathrm N$의 힘이 작용하면

$$
\boldsymbol\tau=(0,0,0.8\cdot10)=(0,0,8)\,\mathrm{N\,m}.
$$

같은 힘을 $\mathbf r'=(0.2,0,0)\,\mathrm m$ 지점에 가하면 $\boldsymbol\tau'=(0,0,2)\,\mathrm{N\,m}$이다. 힘벡터는 동일하지만 기준점까지의 모멘트팔이 다르므로 토크는 다르다. 두 경우 모두 양의 $z$축 방향의 토크이며, 양의 $z$축 쪽에서 보았을 때 반시계 방향의 회전 효과를 나타낸다.

토크와 일은 단위의 차원은 같지만 서로 다른 물리량이다. 일은 내적의 결과인 스칼라이며 줄(J)을 사용하고, 토크는 가위곱의 결과인 축벡터이며 일반적으로 $\mathrm{N\,m}$로 표기한다.

### 5.6. 내적, 가위곱과 스칼라배의 차이

| 연산 | 입력 | 출력 | 기하학적·물리적 의미 |
|---|---|---|---|
| $k\mathbf v$ | 스칼라와 벡터 | 벡터 | 화살표의 확대·축소 및 반전 |
| $\mathbf u\cdot\mathbf v$ | 벡터 2개 | 스칼라 | 평행 방향 성분, 일 |
| $\mathbf u\times\mathbf v$ | 3차원 벡터 2개 | 벡터 | 법선 방향, 면적, 토크 |

두 곱의 용도는 다르다. 내적은 방향에 평행한 성분을 측정하는 데 적합하고, 가위곱은 두 벡터가 이루는 평면에 수직인 방향과 면적을 표현하는 데 적합하다.

## 6. 벡터를 이용한 직선, 평면, 거리의 표현

### 6.1. 직선의 벡터 방정식

점 $A$를 지나고 영벡터가 아닌 방향벡터 $\mathbf v$와 평행한 직선 $L$을 생각하자. 직선 위의 점 $X$로 향하는 변위 $\overrightarrow{AX}$는 $\mathbf v$와 같은 방향 또는 반대 방향이며, $X=A$일 때는 영벡터다.

따라서 어떤 실수 $t$에 대해 $\overrightarrow{AX}=t\mathbf v$이다. 삼각형법칙을 적용하면

$$
\mathbf r_X=\overrightarrow{OX}=\overrightarrow{OA}+\overrightarrow{AX}=\mathbf r_A+t\mathbf v.
$$

이를 직선의 벡터 방정식이라 한다.

$$
\boxed{\mathbf x=\mathbf a+t\mathbf v,\qquad t\in\mathbb R,\quad\mathbf v\ne\mathbf0.}
$$

반대로 이러한 표현을 만족하는 모든 점은 $A$에서 $\mathbf v$ 방향으로 평행이동한 점이므로 직선 위에 있다. 따라서 식은 직선상의 점을 빠짐없이 나타낸다. $t$의 부호는 진행 방향, 절댓값은 이동량의 배율을 결정한다. $0\le t\le1$로 제한하면 $A$에서 $A+\mathbf v$까지의 선분이다.

**예제 6.1.** 점 $A=(1,-2,3)$과 $B=(3,0,2)$는 서로 다르므로 방향벡터를

$$
\mathbf v=\overrightarrow{AB}=(2,2,-1)
$$

로 선택한다. 직선의 벡터 방정식과 매개변수 방정식은

$$
\mathbf x=(1,-2,3)+t(2,2,-1),\qquad
\begin{cases}x=1+2t,\\y=-2+2t,\\z=3-t.\end{cases}
$$

점 $(5,2,1)$은 세 식 모두에서 $t=2$를 만족하므로 직선 위에 있다. 점 $(5,2,2)$는 앞 두 식에서 $t=2$이지만 마지막 식에서 $t=1$이므로 직선 위에 있지 않다.

### 6.2. 평면의 방정식 — 방향벡터와 법선벡터

3차원 공간에서 점 $A$와 영벡터가 아니며 서로 평행하지 않은 방향벡터 $\mathbf u,\mathbf v$가 주어지면, 두 방향으로 자유롭게 이동하여 얻는 점들이 평면을 이룬다.

$$
\mathbf x=\mathbf a+s\mathbf u+t\mathbf v,\qquad s,t\in\mathbb R.
$$

또 다른 표현은 법선벡터(normal vector) 방식이다. 평면의 모든 방향에 수직인 비영벡터 $\mathbf n$이 주어졌다면 평면 위 점 $X$의 변위 $\mathbf x-\mathbf a=\overrightarrow{AX}$는 $\mathbf n$과 직교한다.

$$
\boxed{\mathbf n\cdot(\mathbf x-\mathbf a)=0.}
$$

역으로 위 식을 만족하는 벡터 $\mathbf x-\mathbf a$는 $\mathbf n$에 수직이거나 영벡터이므로 $A$를 지나는 해당 수직 평면 위에 있다.

두 표현은 $\mathbf n=\mathbf u\times\mathbf v$로 연결된다. 가위곱은 두 비평행 방향벡터에 모두 수직인 비영벡터이기 때문이다. 예를 들어 평면 위 세 점 $A,B,C$가 한 직선에 놓이지 않으면 $\mathbf u=\overrightarrow{AB},\mathbf v=\overrightarrow{AC}$를 잡아 법선벡터를 계산할 수 있다.

**예제 6.2.** 세 점 $A=(1,0,0)$, $B=(0,2,0)$, $C=(0,0,3)$을 지나는 평면을 구하자.

$$
\mathbf u=B-A=(-1,2,0),\qquad \mathbf v=C-A=(-1,0,3).
$$

가위곱은

$$
\mathbf n=(2(3)-0(0),\;0(-1)-(-1)(3),\;(-1)(0)-2(-1))=(6,3,2).
$$

법선 방정식에 대입하면

$$
(6,3,2)\cdot(x-1,y,z)=0\iff6x+3y+2z=6.
$$

세 점을 각각 대입하면 좌변이 $6$, $3(2)=6$, $2(3)=6$이므로 모두 평면 위에 있다.

### 6.3. 직선과 평면의 교점

직선 $\mathbf x=\mathbf p+t\mathbf v$와 평면 $\mathbf n\cdot(\mathbf x-\mathbf a)=0$이 주어졌다고 하자. 교점은 두 식을 동시에 만족하는 점이다.

직선식을 평면식에 대입하면

$$
\begin{aligned}
0&=\mathbf n\cdot(\mathbf p+t\mathbf v-\mathbf a)\\
&=\mathbf n\cdot(\mathbf p-\mathbf a)+t(\mathbf n\cdot\mathbf v).
\end{aligned}
$$

따라서 $\mathbf n\cdot\mathbf v\ne0$이면

$$
\boxed{t=\frac{\mathbf n\cdot(\mathbf a-\mathbf p)}{\mathbf n\cdot\mathbf v}}
$$

이고, 교점은 $\mathbf p+t\mathbf v$이다. 분모가 0이면 직선은 평면과 평행하거나 평면 안에 놓인다.

| 조건 | 기하학적 관계 |
|---|---|
| $\mathbf n\cdot\mathbf v\ne0$ | 한 점에서 만남 |
| $\mathbf n\cdot\mathbf v=0$, $\mathbf n\cdot(\mathbf p-\mathbf a)\ne0$ | 평행, 교점 없음 |
| $\mathbf n\cdot\mathbf v=0$, $\mathbf n\cdot(\mathbf p-\mathbf a)=0$ | 직선 전체가 평면 위에 놓임 |

**예제 6.3.** $L:(x,y,z)=(1,0,-2)+t(1,2,3)$과 평면 $x+y+z=7$의 교점을 구하자. 평면에 대입하면 $1+t+2t-2+3t=7$, 즉 $6t=8$이다. 따라서 $t=4/3$이며 교점은

$$
\left(\frac73,\frac83,2\right).
$$

검산하면 $7/3+8/3+2=7$이다.

### 6.4. 점에서 직선까지의 거리

점 $P$에서 직선 $L$에 내린 수선의 발을 $Q$라 하자. 직선에 임의의 다른 점 $X$를 잡으면 삼각형 $PQX$는 직각삼각형이다. 따라서

$$
\|\overrightarrow{PX}\|^2=\|\overrightarrow{PQ}\|^2+\|\overrightarrow{QX}\|^2\ge\|\overrightarrow{PQ}\|^2.
$$

등호는 $X=Q$일 때에만 성립하므로 수선의 길이가 실제 최단 거리다.

직선이 $\mathbf x=\mathbf a+t\mathbf v$이고 점 $P$의 위치벡터가 $\mathbf p$라면, $\mathbf w=\mathbf p-\mathbf a$를 방향 $\mathbf v$에 평행한 성분과 수직 성분으로 분해한다. 4.4절의 정사영을 이용하면

$$
\begin{aligned}
\mathbf q&=\mathbf a+\frac{\mathbf w\cdot\mathbf v}{\|\mathbf v\|^2}\mathbf v,\\
d(P,L)&=\|\mathbf p-\mathbf q\|=\left\|\mathbf w-\frac{\mathbf w\cdot\mathbf v}{\|\mathbf v\|^2}\mathbf v\right\|.
\end{aligned}
$$

3차원에서는 $\mathbf v$를 밑변, $\mathbf w$를 다른 변으로 하는 평행사변형의 면적이 밑변 길이와 수선 길이의 곱이라는 사실로부터 다음 식도 얻는다.

$$
d(P,L)=\frac{\|\mathbf v\times(\mathbf p-\mathbf a)\|}{\|\mathbf v\|}.
$$

**예제 6.4.** 점 $P=(2,1,3)$에서 직선 $\mathbf x=(1,0,0)+t(1,1,0)$까지의 거리를 구하자.

$$
\mathbf w=(1,1,3),\qquad \mathbf v=(1,1,0),\qquad \mathbf w\cdot\mathbf v=2,\qquad \|\mathbf v\|^2=2.
$$

따라서 수선의 발은 $\mathbf q=(1,0,0)+(1,1,0)=(2,1,0)$이고, 거리는 $\|(0,0,3)\|=3$이다. 가위곱 방식으로 검산하면 $\mathbf v\times\mathbf w=(3,-3,0)$이므로 $d=\sqrt{18}/\sqrt2=3$이다.

### 6.5. 점에서 평면까지의 거리

점 $P$에서 법선벡터 $\mathbf n\ne\mathbf0$을 가진 평면 $H$까지의 최단거리는 법선 방향의 수선 길이다. 평면 위 점 $A$에서 $P$로 향하는 벡터 $\mathbf p-\mathbf a$의 법선 방향 성분을 구하면 된다.

$$
\boxed{d(P,H)=\frac{|\mathbf n\cdot(\mathbf p-\mathbf a)|}{\|\mathbf n\|}.}
$$

실제로 평면에 내린 수선의 발의 위치벡터는

$$
\mathbf q=\mathbf p-\frac{\mathbf n\cdot(\mathbf p-\mathbf a)}{\|\mathbf n\|^2}\mathbf n
$$

이므로 $\mathbf n\cdot(\mathbf q-\mathbf a)=0$이다. 또한 $\mathbf p-\mathbf q$가 법선과 평행하므로 평면 위 다른 점 $X$에 대해 $PQX$가 직각삼각형이 된다. 앞 절의 피타고라스 정리와 같은 논리로 $Q$까지의 거리가 최솟값이다.

**예제 6.5.** 점 $P=(3,1,2)$와 평면 $x+2y+2z=3$ 사이의 거리를 구하자. 법선벡터는 $\mathbf n=(1,2,2)$이며 $A=(3,0,0)$은 평면 위에 있다.

$$
\mathbf n\cdot(\mathbf p-\mathbf a)=0+2+4=6,\qquad \|\mathbf n\|=3.
$$

그러므로 $d=|6|/3=2$이다. 수선의 발은

$$
\mathbf q=(3,1,2)-\frac69(1,2,2)=\left(\frac73,-\frac13,\frac23\right).
$$

평면 방정식에 대입하면 $7/3-2/3+4/3=3$이므로 실제로 평면 위에 있다.

## 7. 면적과 부피 — 행렬식의 기하학적 출발점

행렬의 일반적인 구조와 행렬식의 공리적 정의는 01장과 03장에서 다룬다. 여기에서는 가위곱과 정사영으로부터 2차원과 3차원의 면적 및 부피 공식만 해석한다.

### 7.1. 평면의 부호 있는 면적

평면벡터 $\mathbf u=(u_x,u_y)$와 $\mathbf v=(v_x,v_y)$의 $z$성분을 0으로 놓으면

$$
(u_x,u_y,0)\times(v_x,v_y,0)=(0,0,u_xv_y-u_yv_x).
$$

따라서 평행사변형의 면적은

$$
S=|u_xv_y-u_yv_x|=\left|\det\begin{pmatrix}u_x&v_x\\u_y&v_y\end{pmatrix}\right|.
$$

부호가 양수이면 $\mathbf u$에서 $\mathbf v$로 회전하는 작은 각의 방향이 반시계 방향이고, 음수이면 시계 방향이다. 두 벡터의 순서를 교환하면 부호만 바뀌고 실제 면적은 그대로 유지된다.

**예제 7.1.** $\mathbf a=(2,0)$, $\mathbf b=(1,3)$이면

$$
\det[\mathbf a\ \mathbf b]=2(3)-0(1)=6.
$$

밑변 $\mathbf a$의 길이가 2이고 $\mathbf b$의 수직 높이가 3이므로 면적은 $2\cdot3=6$이다. 행렬식의 양의 부호는 순서가 있는 두 벡터가 표준 평면 방향과 일치함을 나타낸다.

### 7.2. 스칼라 삼중곱과 평행육면체 부피

세 벡터 $\mathbf u,\mathbf v,\mathbf w$가 만드는 평행육면체에서 밑면은 $\mathbf u,\mathbf v$가 만드는 평행사변형이다. 밑면적은 $S=\|\mathbf u\times\mathbf v\|$이다. $S>0$일 때 단위법선은

$$
\hat{\mathbf n}=\frac{\mathbf u\times\mathbf v}{\|\mathbf u\times\mathbf v\|}.
$$

높이는 세 번째 화살표 $\mathbf w$의 법선 방향 스칼라 투영의 절댓값이다.

$$
h=|\mathbf w\cdot\hat{\mathbf n}|=\frac{|\mathbf w\cdot(\mathbf u\times\mathbf v)|}{\|\mathbf u\times\mathbf v\|}.
$$

밑면적과 높이를 곱하면

$$
\boxed{V=Sh=|(\mathbf u\times\mathbf v)\cdot\mathbf w|.}
$$

$S=0$이라면 밑면이 퇴화하므로 부피는 0이며 식의 오른쪽도 0이다. 또한 $S>0$이어도 $\mathbf w$가 밑면과 평행하면 높이가 0이므로 부피가 0이다. 따라서 어느 경우에도 위 식이 성립한다.

절댓값을 취하기 전의 $(\mathbf u\times\mathbf v)\cdot\mathbf w$를 스칼라 삼중곱(scalar triple product)이라 한다. 이를 성분으로 전개하면

$$
\begin{aligned}
(\mathbf u\times\mathbf v)\cdot\mathbf w
&=(u_yv_z-u_zv_y)w_x+(u_zv_x-u_xv_z)w_y+(u_xv_y-u_yv_x)w_z\\
&=\det\begin{pmatrix}u_x&v_x&w_x\\u_y&v_y&w_y\\u_z&v_z&w_z\end{pmatrix}.
\end{aligned}
$$

즉, 3차원 행렬식의 절댓값은 세 열벡터가 만드는 평행육면체의 실제 부피이며 부호는 세 벡터의 순서에 따른 방향을 나타낸다.

**예제 7.2.** $\mathbf a=(2,0,0)$, $\mathbf b=(0,3,0)$, $\mathbf c=(1,1,1)$이면

$$
\mathbf a\times\mathbf b=(0,0,6),\qquad (\mathbf a\times\mathbf b)\cdot\mathbf c=6.
$$

밑면적은 6, 단위법선은 $(0,0,1)$, 높이는 $|\mathbf c\cdot(0,0,1)|=1$이므로 부피는 6이다. 세 번째 화살표의 수평 성분 $(1,1,0)$은 높이에 영향을 주지 않는다.

## 8. 연습문제

1. 다음 벡터의 사이각 $\theta$에 대한 $\cos\theta$를 구하시오.
   - (1) $\mathbf u=(-3,5),\ \mathbf v=(2,7)$
   - (2) $\mathbf u=(2,1,3),\ \mathbf v=(1,2,-4)$
   - (3) $\mathbf u=(2,0,1,-2),\ \mathbf v=(1,5,-3,2)$ (고차원 표준내적의 계산)
2. 다음 두 벡터가 만드는 평행사변형의 넓이를 구하시오.
   - (1) $\mathbf u=(2,3,0),\ \mathbf v=(-1,2,-2)$
   - (2) $\mathbf u=(-3,1,-3),\ \mathbf v=(6,-2,6)$
3. 점 $(-1,-1,0),(2,0,1)$을 지나는 직선과 세 점 $(1,-1,0),(1,2,0),(0,0,2)$을 지나는 평면의 교점을 구하시오.
4. $\mathbf a=(2,0)$, $\mathbf b=(1,3)$으로 구성된 $\det[\mathbf a\ \mathbf b]$의 기하학적 의미를 설명하시오.
5. $\mathbf a=(2,0,0)$, $\mathbf b=(0,3,0)$, $\mathbf c=(1,1,1)$으로 구성된 $\det[\mathbf a\ \mathbf b\ \mathbf c]$의 기하학적 의미를 설명하시오.
6. 사람이 동쪽으로 60 m, 북쪽으로 80 m, 서쪽으로 30 m를 이동하였다. 총 이동거리, 변위벡터, 변위의 크기 및 동쪽 기준 방향각을 구하시오.
7. 두 힘 $\mathbf F_1=(6,0)\,\mathrm N$, $\mathbf F_2=(-2,8)\,\mathrm N$이 하나의 점에 작용한다. 합력의 크기와 방향각, 두 힘과 평형을 이루기 위해 추가해야 할 세 번째 힘을 구하시오.
8. 동쪽으로 $2\,\mathrm{m/s}$의 해류가 흐를 때 선박이 지면 기준 정북 방향으로 $5\,\mathrm{m/s}$ 이동하려 한다. 물에 대한 선박의 속도벡터, 속력 및 북쪽 기준 진행각을 구하시오.
9. $\mathbf u=(1,2,3)$을 $\mathbf v=(2,1,-1)$ 방향으로 정사영한 벡터 및 수직 성분을 구하고 두 성분의 직교성을 확인하시오.
10. 힘 $\mathbf F=(6,8)\,\mathrm N$이 일정하게 작용하는 물체가 $\Delta\mathbf r=(3,-2)\,\mathrm m$만큼 이동하였다. 힘이 한 일과 이동 방향의 스칼라 투영을 구하고 결과를 해석하시오.
11. 기준점에서 작용점까지의 위치벡터가 $\mathbf r=(0.5,0,0)\,\mathrm m$이고, 힘이 $\mathbf F=(4,6,0)\,\mathrm N$일 때 토크의 크기와 방향, 모멘트팔의 길이를 구하시오.
12. 직선 $L=(1,0,0)+\mathbb R(0,1,1)$과 점 $P=(3,2,0)$ 사이의 거리 및 수선의 발을 구하시오.
13. 벡터의 합과 차의 크기 공식으로부터 평행사변형 항등식 $\|\mathbf u+\mathbf v\|^2+\|\mathbf u-\mathbf v\|^2=2\|\mathbf u\|^2+2\|\mathbf v\|^2$을 유도하시오. 두 대각선과 두 변의 길이 사이에서 이 식이 무엇을 의미하는지 설명하시오.

## 9. 연습문제 상세 풀이

### 문제 1. 사이각

모든 벡터는 비영벡터이므로 $\cos\theta=(\mathbf u\cdot\mathbf v)/(\|\mathbf u\|\|\mathbf v\|)$를 사용한다.

**(1)**

$$
\begin{aligned}
\mathbf u\cdot\mathbf v&=(-3)(2)+5(7)=29,\\
\|\mathbf u\|&=\sqrt{(-3)^2+5^2}=\sqrt{34},\\
\|\mathbf v\|&=\sqrt{2^2+7^2}=\sqrt{53}.
\end{aligned}
$$

$$\therefore\quad \cos\theta=\frac{29}{\sqrt{1802}}.$$

**(2)**

$$
\begin{aligned}
\mathbf u\cdot\mathbf v&=2(1)+1(2)+3(-4)=-8,\\
\|\mathbf u\|^2&=4+1+9=14,\\
\|\mathbf v\|^2&=1+4+16=21.
\end{aligned}
$$

$$\therefore\quad \cos\theta=-\frac8{\sqrt{294}}=-\frac8{7\sqrt6}.$$

**(3)**

$$
\begin{aligned}
\mathbf u\cdot\mathbf v&=2(1)+0(5)+1(-3)+(-2)(2)=-5,\\
\|\mathbf u\|^2&=4+0+1+4=9,\\
\|\mathbf v\|^2&=1+25+9+4=39.
\end{aligned}
$$

$$\therefore\quad\cos\theta=-\frac5{3\sqrt{39}}.$$

(1)의 각은 예각이고 (2), (3)의 각은 둔각이다. (3)은 4차원에서 정의한 표준내적의 각이며 물리적 공간 속 실제 두 화살표의 각을 측정한 것은 아니다.

### 문제 2. 평행사변형의 면적

**(1)** 밑면을 이루는 두 화살표의 가위곱을 계산한다.

$$
\begin{aligned}
\mathbf u\times\mathbf v&=(3(-2)-0(2),\;0(-1)-2(-2),\;2(2)-3(-1))\\
&=(-6,4,7),\\
S&=\sqrt{(-6)^2+4^2+7^2}=\sqrt{101}.
\end{aligned}
$$

검산하면 $\|\mathbf u\|^2=13$, $\|\mathbf v\|^2=9$, $\mathbf u\cdot\mathbf v=4$이므로 $\|\mathbf u\|^2\|\mathbf v\|^2-(\mathbf u\cdot\mathbf v)^2=117-16=101$이다.

**(2)** $\mathbf v=-2\mathbf u$이므로 두 화살표가 서로 반대 방향이다. 평행사변형의 높이가 0이므로 $S=0$이다. 가위곱으로 검산하면

$$
\mathbf u\times\mathbf v=(1(6)-(-3)(-2),\;(-3)(6)-(-3)(6),\;(-3)(-2)-1(6))=(0,0,0).
$$

### 문제 3. 직선과 평면의 교점

직선의 방향벡터는 $(2,0,1)-(-1,-1,0)=(3,1,1)$이다. 따라서

$$
\mathbf x(t)=(-1,-1,0)+t(3,1,1)=(-1+3t,-1+t,t).
$$

평면의 세 점을 $A=(1,-1,0)$, $B=(1,2,0)$, $C=(0,0,2)$로 놓는다.

$$
\begin{aligned}
\overrightarrow{AB}&=(0,3,0),\\
\overrightarrow{AC}&=(-1,1,2),\\
\mathbf n&=\overrightarrow{AB}\times\overrightarrow{AC}=(6,0,3).
\end{aligned}
$$

$\mathbf n$을 3으로 나누어 법선을 $(2,0,1)$로 사용해도 평면은 변하지 않는다. 평면 방정식은

$$
(2,0,1)\cdot(x-1,y+1,z)=0\iff2x+z=2.
$$

직선식을 대입하면

$$2(-1+3t)+t=2\iff7t=4\iff t=\frac47.$$

따라서 교점은

$$\boxed{\left(\frac57,-\frac37,\frac47\right)}.$$

검산하면 $2(5/7)+4/7=2$로 평면식을 만족하고, 직선식의 $t=4/7$에서도 얻어진다. 법선과 직선 방향의 내적은 7이므로 교점은 유일하다.

### 문제 4. 2차원 행렬식

$$
\det[\mathbf a\ \mathbf b]=\begin{vmatrix}2&1\\0&3\end{vmatrix}=2\cdot3-0\cdot1=6.
$$

두 화살표를 평면에서 원점에 놓으면 밑변 $\mathbf a$의 길이는 2이고, 다른 변 $\mathbf b$의 수평 성분은 $(1,0)$, 수직 성분은 $(0,3)$이다. 따라서 높이는 3이고 넓이는 6이다. 행렬식이 양수이므로 $\mathbf a$에서 $\mathbf b$로 향하는 작은 회전각은 반시계 방향이다. 벡터 순서를 바꾸면 행렬식은 $-6$이지만 면적은 여전히 6이다.

### 문제 5. 3차원 행렬식

$$
\det[\mathbf a\ \mathbf b\ \mathbf c]=\begin{vmatrix}2&0&1\\0&3&1\\0&0&1\end{vmatrix}=2\cdot3\cdot1=6.
$$

$\mathbf a\times\mathbf b=(0,0,6)$이므로 밑면적은 6이고 단위법선은 $\mathbf k=(0,0,1)$이다. $\mathbf c$의 높이는 $|\mathbf c\cdot\mathbf k|=1$이므로 부피는 $6\cdot1=6$이다. 삼중곱도 $(0,0,6)\cdot(1,1,1)=6$과 일치한다. 양의 부호는 세 벡터가 오른손 방향을 이룬다는 뜻이다.

### 문제 6. 이동거리와 변위

동쪽을 $x$축, 북쪽을 $y$축으로 설정한다. 각 이동의 화살표는

$$
\Delta\mathbf r_1=(60,0),\quad \Delta\mathbf r_2=(0,80),\quad \Delta\mathbf r_3=(-30,0)\quad [\mathrm m]
$$

이다. 총 이동거리와 최종 변위는 서로 다르다.

$$
L=60+80+30=170\,\mathrm m,\qquad \Delta\mathbf r=(30,80)\,\mathrm m.
$$

변위 크기는 $\sqrt{30^2+80^2}=10\sqrt{73}\,\mathrm m\approx85.44\,\mathrm m$이며, 동쪽 기준 반시계 방향각은 $\arctan(80/30)\approx69.44^\circ$이다.

### 문제 7. 힘의 합성과 평형

$$
\mathbf F_R=(6,0)+(-2,8)=(4,8)\,\mathrm N.
$$

합력 크기는 $\sqrt{16+64}=4\sqrt5\,\mathrm N$, 방향각은 $\arctan(8/4)\approx63.43^\circ$이다. 합력이 영벡터가 되는 힘의 평형 조건은

$$
\mathbf F_1+\mathbf F_2+\mathbf F_3=\mathbf0
\iff\mathbf F_3=-\mathbf F_R=(-4,-8)\,\mathrm N.
$$

세 번째 힘은 합력과 크기가 같고 방향이 반대인 화살표다. 같은 점에 작용하는 힘의 합을 고려하였으므로 별도의 회전 평형은 요구하지 않는다.

### 문제 8. 해류와 상대속도

동쪽을 $x$축, 북쪽을 $y$축으로 정한다. 원하는 지면 기준 속도와 지면 기준 해류 속도는

$$
\mathbf v_{\text{선박/지면}}=(0,5),\qquad \mathbf v_{\text{물/지면}}=(2,0)\quad [\mathrm{m/s}].
$$

상대속도의 합성식에서

$$
\begin{aligned}
\mathbf v_{\text{선박/물}}&=\mathbf v_{\text{선박/지면}}-\mathbf v_{\text{물/지면}}\\
&=(0,5)-(2,0)=(-2,5)\,\mathrm{m/s}.
\end{aligned}
$$

물에 대한 속력은 $\sqrt{(-2)^2+5^2}=\sqrt{29}\,\mathrm{m/s}$이고, 정북 방향에서 서쪽으로 $\arctan(2/5)\approx21.80^\circ$만큼 기울여 진행해야 한다. 검산하면 $(-2,5)+(2,0)=(0,5)$이다. 이 값은 선박의 물에 대한 속도 방향이며 바람 등의 효과는 고려하지 않는다.

### 문제 9. 정사영 및 수직 성분

$$
\mathbf u\cdot\mathbf v=2+2-3=1,\qquad \|\mathbf v\|^2=4+1+1=6.
$$

따라서

$$
\begin{aligned}
\mathbf p&=\frac16(2,1,-1)=\left(\frac13,\frac16,-\frac16\right),\\
\mathbf r&=(1,2,3)-\mathbf p=\left(\frac23,\frac{11}6,\frac{19}6\right).
\end{aligned}
$$

직교성은 $\mathbf r\cdot\mathbf v=4/3+11/6-19/6=0$으로 확인한다. $\mathbf p$가 $\mathbf v$와 평행하므로 $\mathbf p\cdot\mathbf r=0$이다. 길이의 관계도

$$
\|\mathbf p\|^2+\|\mathbf r\|^2=\frac16+\frac{16+121+361}{36}=\frac16+\frac{83}6=14=\|\mathbf u\|^2
$$

로 성립한다.

### 문제 10. 일과 방향 성분

$$
W=\mathbf F\cdot\Delta\mathbf r=6(3)+8(-2)=18-16=2\,\mathrm J.
$$

이동 방향의 단위벡터는 $(3,-2)/\sqrt{13}$이므로 해당 방향의 힘 성분은

$$
F_{\parallel}=\mathbf F\cdot\frac{\Delta\mathbf r}{\|\Delta\mathbf r\|}=\frac{2}{\sqrt{13}}\,\mathrm N.
$$

힘의 이동 방향 성분이 작지만 양수이므로 한 일도 양수다. 힘의 크기 $10\,\mathrm N$과 이동거리 $\sqrt{13}\,\mathrm m$를 무조건 곱하면 방향 효과를 반영하지 못한다. 검산하면 $F_{\parallel}\|\Delta\mathbf r\|=2\,\mathrm J$이다.

### 문제 11. 토크

$$
\begin{aligned}
\boldsymbol\tau&=(0.5,0,0)\times(4,6,0)=(0,0,3)\,\mathrm{N\,m},\\
\|\boldsymbol\tau\|&=3\,\mathrm{N\,m}.
\end{aligned}
$$

방향은 양의 $z$축이다. $\mathbf r$과 평행한 힘 성분 $(4,0,0)$은 기준점에 대한 회전 효과를 만들지 않고, 수직 성분 $(0,6,0)$만 토크를 발생시킨다. 모멘트팔은 전체 힘의 작용선까지의 거리이므로

$$
d=\frac{\|\boldsymbol\tau\|}{\|\mathbf F\|}=\frac{3}{\sqrt{4^2+6^2}}=\frac{3}{2\sqrt{13}}\,\mathrm m.
$$

이는 위치벡터의 길이 $0.5\,\mathrm m$와 같을 필요가 없다.

### 문제 12. 점과 직선 사이의 거리

직선 위 점을 $A=(1,0,0)$, 방향벡터를 $\mathbf v=(0,1,1)$, $\mathbf w=P-A=(2,2,0)$으로 놓는다.

$$
\mathbf w\cdot\mathbf v=2,\qquad \|\mathbf v\|^2=2.
$$

수선의 발은

$$
Q=A+\operatorname{proj}_{\mathbf v}\mathbf w=(1,0,0)+\frac22(0,1,1)=(1,1,1).
$$

$P-Q=(2,1,-1)$이므로 거리 $d=\sqrt{4+1+1}=\sqrt6$이다. 또한 $(P-Q)\cdot\mathbf v=1-1=0$이므로 $PQ$는 직선에 수직이다.

### 문제 13. 평행사변형의 두 대각선

$OACB$가 두 벡터 $\mathbf u=\overrightarrow{OA}$, $\mathbf v=\overrightarrow{OB}$로 구성된 평행사변형이라고 하자. 두 대각선은 $\overrightarrow{OC}=\mathbf u+\mathbf v$, $\overrightarrow{BA}=\mathbf u-\mathbf v$이다.

정리 2.1 및 2.2에 의해

$$
\begin{aligned}
\|\mathbf u+\mathbf v\|^2&=\|\mathbf u\|^2+\|\mathbf v\|^2+2\|\mathbf u\|\|\mathbf v\|\cos\theta,\\
\|\mathbf u-\mathbf v\|^2&=\|\mathbf u\|^2+\|\mathbf v\|^2-2\|\mathbf u\|\|\mathbf v\|\cos\theta.
\end{aligned}
$$

두 식을 더하면 코사인 항이 소거되므로 원하는 식을 얻는다. 영벡터가 있는 경우에도 직접 대입하여 성립함을 확인할 수 있다. 이 식은 평행사변형의 두 대각선 길이의 제곱합이 인접한 두 변 길이의 제곱합의 두 배임을 뜻한다. $\square$

## 10. 다음 장으로의 연결

지금까지 벡터는 물리적·기하학적 화살표였다. 두 화살표를 더하는 방법과 스칼라배를 정의하고, 좌표를 사용하면 이러한 연산을 수치적으로 계산할 수 있음을 확인하였다. 내적과 가위곱을 이용해 각도, 일, 면적, 부피, 토크도 계산하였다.

그러나 모든 수학적 벡터가 공간 속 화살표인 것은 아니다. 01장에서는 덧셈과 스칼라배가 일정한 법칙을 만족하는 집합을 **벡터공간**으로 정의한다. 행렬, 함수 및 다항식도 그 법칙을 만족하면 벡터로 다룰 수 있다. 기하학적 벡터에서 관찰한 연산이 추상적 벡터공간으로 일반화되는 것이다.

00장에서 사용한 유클리드 길이와 각도는 벡터공간의 정의만으로 자동으로 주어지지 않는다. 04장에서는 별도의 내적 구조를 도입하여 직교성, 노름, 정사영 및 최소제곱으로 확장한다. 또한 01장과 03장에서 행렬식을 일반적으로 정의하고 7절의 면적·부피 해석을 일반화한다.

## 참고문헌

- OpenStax, *University Physics Volume 1*, Ch. 2: [Scalars and Vectors](https://openstax.org/books/university-physics-volume-1/pages/2-1-scalars-and-vectors), [Coordinate Systems and Components of a Vector](https://openstax.org/books/university-physics-volume-1/pages/2-2-coordinate-systems-and-components-of-a-vector), [Algebra of Vectors](https://openstax.org/books/university-physics-volume-1/pages/2-3-algebra-of-vectors), [Products of Vectors](https://openstax.org/books/university-physics-volume-1/pages/2-4-products-of-vectors). 물리량, 화살표, 합성과 분해, 성분 및 벡터의 곱.
- OpenStax, *University Physics Volume 1*, [§7.1 Work](https://openstax.org/books/university-physics-volume-1/pages/7-1-work), [§10.6 Torque](https://openstax.org/books/university-physics-volume-1/pages/10-6-torque). 내적과 가위곱의 물리적 응용.
- OpenStax, *Calculus Volume 3*, [Ch. 2 Vectors in Space, §§2.1–2.5](https://openstax.org/books/calculus-volume-3/pages/2-introduction). 평면 및 공간벡터, 방향코사인, 내적, 가위곱, 직선과 평면, 거리.
- MIT OpenCourseWare, *18.013A Calculus with Applications*, [§4.1 Area, Volume and the Determinant in Two and Three Dimensions](https://ocw.mit.edu/ans7870/18/18.013a/textbook/HTML/chapter04/section01.html). 행렬식과 부호 있는 면적 및 부피의 관계.
