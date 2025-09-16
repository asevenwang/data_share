*gen carbon intensity
gen carbon_intensity = co2_sum_aw/ gdp if gdp > 0 & co2_sum_aw > 0
* discribe data
summarize 
*setting panel
encode code_std, gen(id)
xtset id year
* table 1
xtreg carbon_intensity pop land econ,fe
xtreg carbon_intensity pop land econ population GDP city_size urbanisation,fe
reghdfe carbon_intensity  pop land econ population GDP city_size urbanisation, absorb(id year) vce(cluster id)

*fig 2
bysort id: egen pop_mean = mean(pop)          // 人口均值（人）
bysort citycode year: egen long pop_cityyear = total(population)
egen byte tag_cy = tag(citycode year)
bysort citycode: egen double pop_mean_city = ///
    mean(cond(tag_cy, pop_cityyear, .))
gen byte pop_class = .
replace pop_class = 1 if pop_mean_city < 1000000
replace pop_class = 2 if inrange(pop_mean_city, 1000000, 5000000)
replace pop_class = 3 if pop_mean_city >= 5000000
label define L_pop 1 "Small/Medium (<1m)" 2 "Large (1–5m)" 3 "Megacity (≥5m)", replace
label values pop_class L_pop
drop tag_cy

bysort id: egen urb_mean = mean(urbanisation)   // 城市化率均值（比例）
gen urb_stage = .
replace urb_stage = 1 if urb_mean < 0.30
replace urb_stage = 2 if urb_mean >= 0.30 & urb_mean <= 0.60
replace urb_stage = 3 if urb_mean > 0.60
label define L_urb 1 "Low (<30%)" 2 "Medium (30–60%)" 3 "High (>60%)", replace
label values urb_stage L_urb

reghdfe carbon_intensity  pop land econ population GDP city_size urbanisation if pop_class ==1/2/3 or urb_stage == 1/2/3, absorb(id year) vce(cluster id)

*test
local X pop land econ population GDP city_size urbanisation

fvset base 1 pop_class
reghdfe carbon_intensity c.(`X')##i.pop_class i.year, ///
    absorb(id) vce(cluster id)
foreach v of local X {
    di as text "H0: slope_g1 = slope_g2 = slope_g3 for `v'"
    test (2.pop_class#c.`v' = 0) (3.pop_class#c.`v' = 0)
}
local R ""
foreach v of local X {
    local R `R' (2.pop_class#c.`v' = 0) (3.pop_class#c.`v' = 0)
}
test `R'

*table 2

* M1: Moderator = Urbanisation rate
reghdfe carbon_intensity ///
    c.(pop econ land)##c.urbanisation  /// 三个蔓延 × 调节
    c.population c.GDP c.city_size     /// 其余作为控制
    i.year, absorb(id) vce(cluster id)
eststo M_urb

* M2: Moderator = City size
reghdfe carbon_intensity ///
    c.(pop econ land)##c.city_size     ///
    c.population c.GDP c.urbanisation  ///
    i.year, absorb(id) vce(cluster id)
eststo M_city

* M3: Moderator = GDP
reghdfe carbon_intensity ///
    c.(pop econ land)##c.GDP           ///
    c.population c.city_size c.urbanisation ///
    i.year, absorb(id) vce(cluster id)
eststo M_gdp

* M4: Moderator = Population size
reghdfe carbon_intensity ///
    c.(pop econ land)##c.population    ///
    c.GDP c.city_size c.urbanisation   ///
    i.year, absorb(id) vce(cluster id)
eststo M_pop

*fig 3
margins, dydx(econ) at(urbanisation=(0(0.05)1))
marginsplot, recast(line) recastci(rarea) ///
    ciopt(intensity(30)) ///
    title("a)") ///
    ytitle("Effects linear prediction") ///
    xtitle("urbanisation rate") ///
    legend(off)

gen ln_population = ln(population)
margins, dydx(econ) at(ln_population=(7(0.5)16))
marginsplot, recast(line) recastci(rarea) ///
    ciopt(intensity(30)) ///
    title("b)") ///
    ytitle("Effects linear prediction") ///
    xtitle("ln_population size") ///
    legend(off)

*table 3

local Y   carbon_intensity                
local X   pop econ land                   
local M   m_rc                           
local C   GDP city_size urbanisation population 
local id  id                             
local t   year                         
local cl  id                       
* ====================

* 1) IV → DV（总效应 c）
reghdfe `Y' c.`X' `C' i.`t', absorb(`id') vce(cluster `cl')

* 2) IV → MV（路径 a）
reghdfe `M' c.`X' `C' i.`t', absorb(`id') vce(cluster `cl')
scalar a  = _b[`X']
scalar sa = _se[`X']

* 3) IV + MV → DV（直接效应 c' 与路径 b）
reghdfe `Y' c.`X' c.`M' `C' i.`t', absorb(`id') vce(cluster `cl')
scalar b  = _b[`M']
scalar sb = _se[`M']

* 4) Sobel / Zsobel
scalar Zsobel = (a*b)/sqrt(b^2*sa^2 + a^2*sb^2)
scalar p_two  = 2*normal(-abs(Zsobel))     // 双侧 p 值
scalar p_one  = normal(-abs(Zsobel))       // 单侧 p 值（阈值 1.65≈10%）

display as text "Sobel Z = " %6.3f Zsobel ///
    "   p(two-sided) = " %6.4f p_two "   p(one-sided) = " %6.4f p_one
display as text "Indirect effect (a*b) = " %9.4f (a*b)

*si 1
summarize

*si 2
/* model4: FE – City（城市固定效应 + 年度效应） */
reghdfe `Y' c.(`X') c.(`C'), absorb(`cl' `t') vce(cluster `cl')
/* model5: Time FE, No Controls（只有年度虚拟变量，不加控制变量、无个体 FE） */
reghdfe `Y' c.(`X') i.`t', vce(cluster `cl')
/* model6: Time FE + Controls（年度虚拟变量 + 全部控制变量、无个体 FE） */
reghdfe `Y' c.(`X') c.(`C') i.`t', vce(cluster `cl')
/* model7: Short Time Sample（短期样本窗口，含个体 FE + 年度效应） */
local t0  2010
local t1  2017
reghdfe `Y' c.(`X') c.(`C') i.`t' if inrange(`t', `t0', `t1'), absorb(`id') vce(cluster `cl')
/* model8: Random Sample 0.8（按 id 抽取 80% 个体，固定随机种子；含个体 FE + 年度效应） */
capture drop _u_id _u80 samp80
set seed 20240601
bys `id': gen double _u_id = runiform() if _n==1
bys `id': egen double _u80 = max(_u_id)
gen byte samp80 = (_u80 < 0.8)

reghdfe `Y' c.(`X') c.(`C') i.`t' if samp80, absorb(`id') vce(cluster `cl')

/* model10: Different Areas（六大区域分组；含个体 FE + 年度效应） */
* 若 area 为数值带标签，转成字符串以便筛选

reghdfe `Y' c.`X' `C' i.`t' if area_code == 1/2/3/4/5/6, absorb(`id') vce(cluster `cl')

*si 4

gsreg carbon_intensity `xlist',fixvar(pop land econ) ncomb(1,4) vselect

*si 5
xtreg carbon_intensity `X', fe
estimates store FE

xtreg carbon_intensity `X', re
estimates store RE

hausman FE RE, sigmamore constant







