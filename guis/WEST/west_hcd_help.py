"""Help pages of the WEST HCD planner (west_hcd_gui.py), one per parameter group."""

HELP = {}

HELP['shot'] = ('Reference shot', """\
기준 shot에서 플라즈마 profile과 시작값을 읽는다.

Shot, Time [s], +- dt [s]
  /Users/mjchoi/Work/data/WEST/{shot:06d}/WEST.{shot:06d}.h5 에서 Time +- dt 구간 평균을 읽는다.
  (환경변수 FLUCTANA_DATA가 있으면 $FLUCTANA_DATA/WEST/ 에서 읽는다.)
  읽는 값: Bt, Ip, 선평균 밀도 nbar, P_LH1 / P_LH2, N_LH1 / N_LH2, NICE 평형(EQ_1: R_axis, a, elongation, q profile),
  SECE Te (HFS 채널을 fit해 Te0, alpha_T를 정함), ECE 채널 위치(RPOS).

Load
  shot에서 읽을 수 있는 값으로 그 칸들을 채운다. shot에서 읽지 않는 칸(EC/IC 설정, 모델 계수 등)은
  지금 들어 있는 값을 그대로 둔다 (시각만 바꿔 다시 불러와도 계획값이 지워지지 않음).
  Time 밖(shot이 끝난 뒤 등)이거나 Bt, Ip, R_axis, a를 읽을 수 없으면 불러오지 않고 이유를 상태 줄에 쓴다.
  nbar를 읽을 수 없으면 default 값을 쓰고 상태 줄에 적는다. dt는 0보다 커야 한다.
  데이터 정리: ECE의 '-1000 eV'(데이터 없음 표시)와 LH 파워의 약 -3.28 MW(꺼짐 표시)는 버리고 평균한다.
  N_LH는 런처가 꺼져 있으면 0이고 가끔 튀는 값이 있어, 구간 안에서 1보다 큰 값의 중앙값을 쓴다.
  그 런처가 구간 내내 꺼져 있었거나 N_LH 데이터가 없으면 n|| 칸은 지금 값을 그대로 둔다.
  Shot 정보 줄의 LH 파워와 N||는 측정값이고, ECE fit을 못 하면 'Te0 not fitted'로 표시한다.

입력칸 색
  흰색    shot에서 읽은 값 그대로 (Bt, Ip, nbar, Te0, alpha_T, R_axis, a, kappa, q0, LH1/LH2 파워와 n||)
  노란색  shot 값에서 바꾼 칸. shot에서 읽지 않는 칸은 default 값에서 바꾼 칸
  회색    default 값 (shot에서 읽지 않는 칸: EC/IC 설정, LH 모델 계수, 거울 위치, 가장자리 값 등)
  빨간색  숫자로 읽을 수 없는 값
  EC 파워(P_ECH)와 IC 파워(P_ICH1-3)는 westdata가 읽을 수 있을 때만 shot 값이 된다 (altair의 IMAS;
  지금까지 만든 hdf5 파일에는 없음). 읽을 수 있으면 EC를 쓰지 않은 shot에서 0.7 MW 칸은 노란색이 되고,
  읽을 수 없으면 '모름'으로 보고 회색으로 둔다 (없다고 0으로 가정하지 않는다).
  LH 파워가 0.05 MW보다 작은 시각에는 칸에 default 값이 들어가고 shot 값(약 0)과 달라 노란색이 된다.
  Reset은 shot 값 칸은 마지막 Load 값으로, 나머지 칸은 default로 되돌린다 (다시 읽지 않음).
  Run과 Profiles only는 Shot/Time 칸이 불러온 shot과 같을 때만 계산한다 (다르면 먼저 Load).
  Load는 누를 때마다 데이터를 새로 읽는다 (IMAS가 갱신됐을 수 있으므로).
  EC 입사각의 내장 default는 toroidal 15, poloidal -10 deg이다.

Save as default (왼쪽 아래 버튼)
  지금 모든 칸(Experiment, Machine, Map 탭)과 refraction 체크의 값을 default로 저장한다.
  파일은 tools/west_hcd_defaults.json. 다음 실행부터 시작값이 되고, shot을 불러올 때 shot에서 읽지 않는 칸에 쓰인다.
  shot에서 읽는 칸(Bt, Ip 등)도 저장되지만, 그 값은 shot을 불러오기 전에만 보인다.
  저장 직후 회색/노란색 판정도 새 default 기준으로 바뀐다. 파일을 지우면 내장 default로 돌아간다.

Shot 탭 (출력 창 첫 번째)
  check_west_plasma_control.py를 줄인 것. 왼쪽은 시간 변화 (Ip와 Bt, P_LH1 / P_LH2 / P_Ohm / P_rad_core,
  ne와 W_MHD, q0 / q_min과 q=2 shear, 중심과 HFS의 ECE Te), 오른쪽은 고른 시각의 q와 SECE Te profile,
  평형(자속면, 벽, SECE 채널 위치, EC cold resonance).
  시간 그래프를 클릭하거나 <- / -> (0.1 s), shift + <- / -> (0.01 s)로 시각을 고르면 Time 칸에 들어간다.
  'Load at this time'을 누르면 그 시각의 profile로 모든 칸을 다시 채운다.

여러 shot 비교 (기준 shot 고르기)
  Shot 탭 위의 Shots 칸에 shot 번호를 공백으로 넣고 Compare (또는 Enter). 기준 shot은 자동으로 포함된다.
  - 그래프: shot마다 색이 다르고, 선 모양이 양을 구분한다 (P: LH1 실선, LH2 -., Ohm --, P_rad :;
    오른쪽 축 Bt, W_MHD, shear는 점선; Te는 중심 실선, HFS 점선).
  - 오른쪽: 모든 shot의 q (선)와 ECE Te (원), LCFS. 자속면과 ECE 채널은 기준 shot만 그린다.
  - 아래 표: 고른 시각의 Bt, Ip, Bt/Ip, ne, P_LH1/2, q0, q=2의 HFS R과 shear, 중심 ECE Te, W_MHD.
    제목을 누르면 그 열로 정렬 (다시 누르면 반대), 줄을 누르면 그 shot과 시각이 Reference shot 칸에 들어간다.
    이어서 'Load at this time'. 기준 shot의 줄은 굵게 표시.
  q profile 환산(q ∝ Bt/Ip)은 가열 상태가 비슷하고 Ip가 +-20 % 안일 때 q=2 위치가 1-2 cm 안에서 맞았으므로,
  목표 Bt/Ip, LH 파워, 밀도에 가까운 shot과 시각을 기준으로 고르는 것이 좋다.
  비교용 shot은 저장해 두어 다시 읽지 않는다 (기준 shot은 Load 때마다 새로 읽음) (altair의 IMAS에서는 shot마다 수 초 걸릴 수 있음).

shot이 하는 역할
  - q profile: 측정 q를 Bt/Ip로 환산해 쓴다 (Experiment 탭의 q profile).
  - ECE 채널: shot의 채널 위치를 Bt에 비례해 옮겨 ECE distribution 탭에 그린다.
  - Bt-Ip map의 노란/검은 점선은 shot의 Bt/Ip 비율이다.
""")


HELP['lh'] = ('LH  (lower hybrid heating and current drive, 3.7 GHz)', """\
LH1 = FAM, LH2 = PAM 두 런처. 주파수 3.7 GHz. 출처: WEST User Portal LHCD 기술 문서.
파워가 0인 런처는 계산과 그림에서 빠진다.
입력 위치: n|| launched, Power는 Experiment 탭, Frequency, Grill radius, LH model은 Machine 탭.

Power  [MW]   (런처별)
  LH1/FAM 최대 4 MW, LH2/PAM 최대 3 MW. 0이면 그 런처는 계산과 그림에서 빠진다.
  shot을 읽으면 측정 P_LH1, P_LH2로 채워진다.

n|| launched   (런처별)
  발사 평행 굴절률. FAM 2.0 +- 0.3, PAM 1.7 +- 0.3 범위에서 조절 가능.
  shot을 읽으면 측정 N_LH1, N_LH2 (런처가 켜져 있을 때의 중앙값)로 채워진다.
  문턱 (ohmic 0.33 MA에서 ≈ 1.73) 근처에서는 0.05 차이로 흡수량이 크게 바뀐다.
  발사 스펙트럼은 n|| launched를 중심으로 폭 Spectrum width인 Gaussian으로 본다.
  스펙트럼의 각 성분은 LFS 중앙면을 따라 n|| = n||0 * R_grill / R 로 들어간다.
    접근성  축까지 가는 동안 n|| >= n_acc(ne, B) + Acc. margin 이어야 한다.
            (밀도가 높거나 B가 낮으면 n_acc가 커진다.) 못 미치는 성분은 가장자리에서 잃는다고 본다.
    첫 통과  폴로이달 자기장에 의한 n|| 상향 이동 상한이 ELD 조건 n|| >= c / sqrt(Te[keV])에
            닿는 곳에서 흡수된다 (Abs. length).
    다중 통과  첫 통과에서 남은 파워는 여러 번 반사된 뒤 dP/dV ∝ ne Te 모양으로 모두 흡수된다고 본다.
  WEST 2026 (#66013-66028) 측정으로 보정했다 (reports/WEST_2026_LH_deposition.md):
    ohmic 0.33 MA에서 N// 문턱 ≈ 1.73, LH 켜짐 직후 가열 profile이 rho 0-0.45에서 넓고 중심이 약간 높음.

Frequency [GHz]: 3.7 (장치 고정값).
Grill radius [m]: 2.99 (가정값). n|| 상향 이동의 기준 반경.

LH model (휴리스틱)
  ELD c        ELD 조건 n|| >= c / sqrt(Te[keV])의 상수 (기본 6.5).
  n|| cap      n|| 상향 이동의 상한 (기본 10).
  Abs. length  첫 통과에서 ELD 조건을 만족하는 영역의 흡수 e-folding 길이, rho 단위 (기본 0.2).
  CD eff.      전류 구동 효율 eta [1e19 A/W/m^2]: I_LH = eta * P_abs / (nbar * R) (기본 0.7).
  Spectrum width  발사 n|| 스펙트럼의 Gaussian 폭 (기본 0.04). 문턱이 얼마나 날카로운지를 정한다.
                  0이면 n|| launched 하나만 쓴다.
  Acc. margin  접근성 여유: n|| >= n_acc + margin (기본 0.14). ohmic 문턱 1.73에 맞춘 값이다
               (alpha_n 0.5 기준. ne profile이 다르면 같은 문턱에 다른 margin이 필요하다).

주의 (기존 데이터와 비교한 결과)
  - 맞는 것 (WEST 2026): ohmic N// 문턱 (1.70에서 중심 가열이 1.77의 약 0.55배),
    LH 켜짐 직후 가열 profile 모양 (rho 0.2, 0.4에서 중심 대비 ≈ 0.9, 0.65), 문턱 위에서 N//에 약한 의존성.
  - 모델의 rho < 0.45 흡수 (≈ 0.5)는 측정된 30 ms 직접 전자가열 (0.2-0.3)의 약 2배다
    (측정은 하한값: 고에너지 전자, 수송, 가장자리 손실이 빠져 있음).
  - 맞지 않는 것: Ip 0.28 MA에서 중심 가열이 ≈ 25 % 작아지는 것 (모델은 0-10 %).
    EC 가열 중의 높은 문턱 (≈ 1.85)은 alpha_n을 0.1-0.2로 낮추면 (ne 평탄화 가정) 재현된다.
  - 다중 통과 손실은 넣지 않았다. 접근 가능한 성분은 모두 흡수된다고 본다.
  - 경향 비교용으로 쓴다. 정량은 C3PO/LUKE 같은 ray tracing + Fokker-Planck 계산이 필요하다.
""")

HELP['ech'] = ('EC  (ECH / ECCD, gyrotron 1, O1)', """\
전자 사이클로트론 가열(ECH)과 전류 구동(ECCD). 기본 공명(fundamental) O-mode (O1).
TH1511 gyrotron 1대, 옛 Tore Supra launcher의 equatorial 거울. 출처: Delpech et al., FED 2023 / IEEE TPS 2026.
P in plasma = 0이면 EC를 끈 것으로 보고 계산과 그림에서 뺀다.
입력 위치: P in plasma, Toroidal, Poloidal은 Experiment 탭, 나머지 (Source, Mirror, Absorption)는 Machine 탭.

Source
  Frequency [GHz]   104.9 (TE20,8, 설계값 104.92). 켠 뒤 약 100 ms 동안 0.2 GHz 변화 -> 흡수 위치 +-0.5 cm.
                    켤 때마다 107.5 GHz 경쟁 모드가 최대 4 ms 나오고 ECE에 보인다.
  Harmonic          1 (O1). cold 공명 R = 27.99 GHz/T * n * Bt * 2.5 / f.
  P in plasma [MW]  창에서 1 MW (시험대 1 MW/5 s, 반복 0.8 MW). 기본 0.7 MW로 가정.
                    2025년 WEST 실적은 0.3-0.5 MW, 100 ms 미만. 0이면 EC를 끈 것으로 보고
                    Bt-Ip map에 EC 선이 그려지지 않는다. ECCD 전류 추정에 쓰인다.
  Pulse [s]         GUI에는 없다 (기본 3 s; 명령줄 --ec-len). launcher 한계 경고에만 쓰인다.
                    한 줄 한계 (1000회 사용 기준): 1 MW 10 s, 0.9 MW 20 s, 0.8 MW 30 s, 0.7 MW 500 s.

Launcher
  Toroidal [deg]    0 = 순수 가열(수직 입사). 각을 주면 N|| = R_L cos(pol) sin(tor) / R 가 생겨
                    Doppler 이동으로 흡수가 cold 공명보다 LFS로 간다 (15-20 deg에서 약 10-16 cm).
                    모델은 |N|||만 써서 co/ctr 방향을 구분하지 않는다 (실제 부호 정의는 확인 필요).
                    GUI 기본값 15 deg.
  Poloidal [deg]    + 가 위쪽. 0이 아니면 빔이 mid-plane을 벗어나 Z != 0에서 흡수된다.
                    이때 q=2와는 같은 flux surface(rho)로 비교한다. 예: -10 deg -> Z 약 -20 ~ -27 cm.
                    흡수점이 아래로 갈수록 중심(작은 rho)에 들어가지 못한다. GUI 기본값 -10 deg.
                    두 각 모두 +-25 deg 범위. 보정 오차 toroidal +-0.4, poloidal +-0.6 deg.
                    shot 중에는 바꿀 수 없다 (구동부 hysteresis). 플라즈마에서는 아직 (0, 0)만 썼고,
                    비스듬한 입사에는 편광기 각도(ECPOL 계산)를 새로 준비해야 한다.
  Mirror R [m]      3.5 (가정값; 논문에 없음). N||에만 들어가 영향이 작다.
  Mirror Z [m]      0. gyrotron 1은 세 조향 거울 중 equatorial 거울에 연결되어 있다.

Absorption / current drive
  refraction        켜면 cold O-mode ray(N^2 = 1 - wpe^2/w^2)로 빔 경로를 계산한다. 끄면 직선 빔.
                    수평 입사에서는 흡수 반경이 바뀌지 않고, poloidal 각이 있으면 빔이 밀도가 높은 중심에서
                    멀어지는 쪽으로 휘어 흡수점이 수 cm 바깥으로 간다.
  v||/v_te          공명 전자의 평행 속도 / 열속도 u. 공명 조건 Omega/omega = 1 + (u beta)^2/2 - |N||| u beta,
                    beta = sqrt(Te / 511 keV). 기본 2.5 (오차 예산에서 2-3).
  zeta0 (CD)        ECCD 효율 계수. I = zeta * P * Te / (3.27 R n19),
                    zeta = zeta0 (1 - 1.4 sqrt(eps)) min(|N|||/0.3, 1). 크기 추정용.
""")

HELP['ic'] = ('IC  (ICRH, H minority in D)', """\
이온 사이클로트론 가열(ICRH), D 플라즈마의 H minority 가열. 안테나 1대.
Profiles 탭에만 쓰인다 (Bt-Ip map에는 영향 없음). 파워가 0이면 계산과 그림에서 빠진다.
입력 위치: Frequency, Power는 Experiment 탭, Harmonic, k|| dipole, Tail energy는 Machine 탭.
출처: WEST ICRH 기술 문서, Mazzi et al. NF 2026.

Frequency [MHz]   공칭 48, 53, 55.5, 57, 63 MHz (각 +-2), 발전기 46-65 MHz.
                  H 공명 R = n * f_cH(1 T) * Bt * 2.5 / f.
                  Mazzi 2026: 최적 위치는 축에서 HFS 쪽 약 7 cm (3.5 T에서 약 54.4 MHz).
Harmonic          1.
Power [MW]        1 MW 1000 s, 2 MW 60 s, 3 MW 30 s. 0이면 IC를 끈 것으로 보고 그림에서 빠진다.
k|| dipole [1/m]  pi / 0.225 m (스트랩 간격) = 14. Doppler 폭 계산에 쓰인다.
Tail energy [keV] minority 꼬리 에너지 (가정 10 keV). Doppler 폭에 쓰인다.
""")

HELP['eq'] = ('Equilibrium', """\
Profiles 탭의 계산에 쓰이는 한 점의 Bt, Ip. Bt-Ip map에서는 빨간 + 로 표시된다
(지도 자체는 Bt와 Ip를 Map 탭의 scan 범위에서 훑는다).

Bt (R = 2.5 m)  [T]
  R0 = 2.5 m에서의 진공 토로이달 자기장. B(R) = Bt * 2.5 / R.
  장치 최대는 3.7 T (shot 파일에는 '3.7 T' 운전이 3.76 T로 기록됨; 3.8 T를 넘으면 경고).
  영향: EC 공명 위치(R_res ∝ Bt), ECE 채널 위치(∝ Bt), H minority IC 공명(∝ Bt),
        LH 접근성(전자 사이클로트론 주파수), q profile (q ∝ Bt/Ip).
  Bt 0.05 T 변화 = EC 공명과 ECE 채널 약 3.3 cm 이동.

Ip  [MA]
  플라즈마 전류. 장치 최대 1 MA.
  영향: q profile (q ∝ 1/Ip: Ip를 올리면 q=2가 바깥으로), 폴로이달 자기장 Btheta
        (LH n|| 상향 이동의 상한이 Btheta에 비례 -> 첫 통과 흡수 비율과 위치가 Ip에 의존).

R axis, Minor r. a, Elongation: shot의 NICE 평형(EQ_1)에서 읽은 값. 바꾸면 모든 계산의 반경 좌표가 바뀐다.

R axis [m]      자기축 R. rho 계산의 중심.
Minor r. a [m]  소반경. rho = sqrt((R - R_axis)^2 + (Z / kappa)^2) / a.
Elongation      kappa. 단면을 타원으로 근사한다 (Shafranov shift, 삼각도 없음).
                mid-plane을 벗어난 EC 흡수점(poloidal 각)에서 이 근사가 가장 거칠다.
Ion mass [amu]  주 이온 질량수 (D = 2). LH 접근성(이온 플라즈마 주파수)에 쓰인다.
""")

HELP['q'] = ('q profile', """\
measured (기본)
  shot의 NICE q (편광간섭계 포함, EQ_1)를 Time +- dt에서 평균하고
  q(rho) = q_shot(rho) * (Bt / Bt_shot) * (Ip_shot / Ip) 로 환산한다. profile 모양은 고정.
  q=2 위치와 그곳의 shear는 Bt/Ip로만 정해진다 (map의 shear 등고선이 원점을 지나는 직선인 이유).
  검증 결과: 가열 상태가 비슷하고 Ip가 +-20 % 안이면 q=2 위치가 1-2 cm 안에서 맞는다.
  LH가 전류 분포를 바꾸거나 Ip가 아직 올라가는 중이면 맞지 않는다.
  ohmic 기준이 필요하면 ohmic 구간의 Time을 고른다 (예: 63702 2.4 s, dt 0.1).

analytic
  j ~ (1 - rho^2)^nu, nu = qa / q0 - 1, qa는 Bt, Ip, a, kappa로 계산.
  q0  축의 q (analytic일 때만 쓰임; measured를 고르면 칸이 잠긴다).
""")

HELP['ne'] = ('ne profile', """\
shot 파일에 밀도 profile이 없어서 해석적 모양을 쓴다.
  ne(rho) = ne0 [f + (1 - f)(1 - rho^2)^alpha_n],  ne0는 중심 시선 평균이 nbar가 되도록 정한다.

nbar [1e19 m^-3]  선평균 밀도. shot을 읽으면 측정값.
alpha_n           peaking. 클수록 중심이 뾰족하다 (기본 0.5).
edge f            가장자리 밀도 / ne0 (기본 0.3).

영향
  - LH: 접근성 (밀도가 높으면 중심 접근이 막힘)과 흡수 위치, 구동 전류 (∝ 1/nbar).
  - EC: 굴절 (ray 경로), ECCD 전류 (∝ 1/ne), O-mode 차단 (ne0 / n_cutoff가 Experiment 탭에 표시됨).
  - Bt-Ip map의 오차 예산은 alpha_n 0.25-1, nbar +-15 %를 ne profile 불확실성으로 넣는다.
""")

HELP['te'] = ('Te profile', """\
Te(rho) = Te_edge + (Te0 - Te_edge)(1 - rho^2)^alpha_T.
shot을 읽으면 Te0와 alpha_T를 SECE HFS 채널에 fit한 값으로 채운다.

Te0 [keV]      중심 온도.
alpha_T        peaking. 클수록 중심이 뾰족하다.
Te edge [keV]  가장자리 온도 (기본 0.05).

영향
  - LH: ELD 조건 n|| >= c / sqrt(Te) (뜨거울수록 낮은 n||에서도 흡수).
  - EC: 상대론 / Doppler 이동 (beta = sqrt(Te / 511 keV)), ECCD 전류 (∝ Te).
주의: Bt, Ip를 바꿔도 Te profile은 그대로 둔다 (수송 계산 없음).
""")

HELP['scan'] = ('Scan range', """\
Bt-Ip map이 훑는 범위.

Bt from / to [T]   기본 3.2-3.76.
Ip from / to [MA]  기본 0.30-0.50. 고른 Bt의 점과 오차 막대가 범위를 벗어나면 Ip 축이 자동으로 넓어진다.
EC와 q=2가 맞는 선은 Bt 0.05 T 간격으로 찾는다.
""")

HELP['target'] = ('EC target and ECE', """\
EC inside q=2 by [cm]
  EC 흡수 위치를 q=2에서 얼마나 안쪽(축 쪽)에 둘지. 0이면 q=2 위. 지도의 굵은 선이 이 조건이다.
  instead: fraction  체크하면 대신 'q=2 반경의 몇 배'로 정한다 (0 = 축, 1 = q=2).
  비교는 flux surface(rho) 기준이다: poloidal 각이 있으면 흡수점이 mid-plane 밖에 있어도 같은 면이면 맞는 것.

Selected Bt values [T]
  이 Bt들에서 맞는 Ip를 정확히 찾아 오차 막대와 지도 아래 표(Ip, Ip low/high, q=2 shear)에 보인다.

ECE coverage around q=2 [cm]
  q=2 양쪽으로 ECE 채널이 덮어야 하는 거리. ECE distribution 탭의 회색 띠, 터미널 표의 coverage 판정에 쓰인다.

Extra line [cm]
  0이 아니면 EC가 그만큼 더 안쪽에 있는 조건의 선을 얇게 더 그린다.
""")

HELP['error'] = ('Error budget', """\
고른 Bt의 오차 막대와 맞춘 선을 따른 띠. 각 요인이 EC와 q=2의 간격을 dd만큼 바꾸면,
다시 맞추는 데 필요한 Ip 변화는 -dd / (d(간격)/dIp)이다. 요인들은 위쪽과 아래쪽을 따로 제곱합한다.
요인별 크기는 Log 탭의 'error budget' 표 두 개(cm, kA)에 나온다.

Plasma R position [+- cm]   플라즈마 반경 방향 위치 오차 (가정 1 cm).
Plasma Z position [+- cm]   수직 위치 오차 (가정 1 cm).
q=2 radius (q model) [+- cm] q profile 환산의 오차 (기본 1.5 cm, 다른 shot과 비교한 검증 결과).
Doppler u from / to         공명 전자 속도 범위 (기본 2-3).
그 밖에 자동으로 들어가는 요인
  - launcher 각도 보정 오차: toroidal +-0.4, poloidal +-0.6 deg (Delpech 2026)
  - ne profile (굴절): alpha_n 0.25-1, nbar +-15 %   (refraction이 꺼져 있으면 대신 '굴절 유무' 한쪽 오차)
""")

HELP['color'] = ('Colour of the Bt-Ip map', """\
지도 바탕색으로 보일 값. 바꾸면 다시 계산하지 않고 바로 다시 그린다.

lh-q2       q=2 안쪽에서 흡수된 LH 파워 [MW]. q < 2 영역 가열이 목표일 때의 기본 지표.
lh-pabs     흡수된 LH 파워 [MW] (접근 가능한 스펙트럼 비율 x P_LH; 첫 통과 + 다중 통과).
lh-rho50    LH 증착의 중앙값 rho.
lh-rho16    흡수된 LH 파워 중 가장 안쪽 16 %가 들어가는 rho (중심까지 얼마나 들어가는지).
lh-current  LH 구동 전류 [kA] = eta * P_abs / (nbar * R). 모양은 lh-pabs와 같다.
ec          EC 흡수 위치와 q=2의 간격 [cm] (파랑: q=2 바깥, 빨강: 안쪽).

회색 영역: 모델에서 LH 흡수가 없는 곳. 흰 선: q=2의 magnetic shear.
LH 값은 휴리스틱 모델이므로 경향 비교용이다 (LH 도움말 참고).
""")

# 'ne & Te profiles' group : one help page for both
HELP['nete'] = ('ne & Te profiles', 'ne (왼쪽 열)\n' + HELP['ne'][1] + '\nTe (오른쪽 열)\n' + HELP['te'][1])
