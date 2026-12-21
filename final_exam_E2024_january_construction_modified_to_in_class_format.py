import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
import fixed_income_derivatives_E2026_2 as fid
import matplotlib.pyplot as plt

# # Help to create realistic data - SHOULD NOT BE PART OF THE SOLUTION!!!!!
# strike_observed = 0.055
# a_hwev, sigma_hwev = 2, 0.02
# alpha_caplet = 0.5
# N_caplet = 21
# T_caplet = np.array([i*alpha_caplet for i in range(0,N_caplet)])
# p_caplet = fid.for_values_in_list_find_value_return_value(T_caplet,T_inter,p_inter,precision = 10e-8)
# caplet_price_market = fid.caplet_prices_hwev(strike_observed,a_hwev,sigma_hwev,T_caplet,p_caplet)
# np.random.seed(2)
# caplet_price_market[2:] += caplet_price_market[2:]/500*np.random.randn(1,N_caplet-2)[0]
# caplet_prices = np.round(10000*caplet_price_market,4)/10000
# print(f"caplet prices")
# print(10000*caplet_prices)

# # SHOULD NOT BE PART OF THE SOLUTION!!!!!
# p_caplet = fid.for_values_in_list_find_value_return_value(T_caplet,T_inter,p_inter,precision = 10e-8)
# caplet_price_market = fid.caplet_prices_hwev(strike_observed,a_hwev,sigma_hwev,T_caplet,p_caplet)
# np.random.seed(2)
# caplet_price_market[2:] += caplet_price_market[2:]/2000*np.random.randn(1,N_caplet-2)[0]

# price_caplet_market = np.array([0, 0, 3.5877, 19.1581, 32.2681, 37.2843, 36.3076, 32.2075, 26.9387, 21.0443, 16.2645, 12.149,
# 8.5197, 6.3724, 5.1445, 3.9669, 2.8291, 2.1018, 1.668, 1.4227, 1.2931])
# iv_swaption_market = np.array([0.345395, 0.298084, 0.264592, 0.234252, 0.213592, 0.186627, 0.178396, 0.164382, 0.162507, 0.162613, 0.169355, 0.168745, 0.177769])

# Data construction
M = 360
mesh = 1/12
T_star = np.array([mesh*i for i in range(0,M+1)])
f_inf_star = 0.045
a_star = (-0.016,0.03)  # , 0.01
b_star = (0.55,0.5)  # , 0.4
param_star = (f_inf_star,a_star,b_star)
f_star = fid.f_ns(param_star,T_star)
p_star = np.exp(-fid.F_ns((f_inf_star,a_star,b_star),T_star))
R_star = fid.spot_rates_from_zcb_prices(T_star,p_star)

# Caplet market prices
strike_observed = 0.055
a_hwev, sigma_hwev = 2, 0.02
alpha_caplet = 0.5
N_caplet = 21
T_caplet = np.array([i*alpha_caplet for i in range(0,N_caplet)])
p_caplet = fid.for_values_in_list_find_value_return_value(T_caplet,T_star,p_star,precision = 10e-8)
L_caplet = fid.forward_libor_rates_from_zcb_prices(T_caplet,p_caplet,horizon = 1)
caplet_price_market = fid.caplet_prices_hwev(strike_observed,a_hwev,sigma_hwev,T_caplet,p_caplet)
np.random.seed(1)
caplet_price_market[2:] += caplet_price_market[2:]*np.random.randn(1,N_caplet-2)[0]/1000
print(f"Caplet market prices after adjustment")
print(np.round(caplet_price_market*10000,4))

# Swaption market prices
T_n, T_N = 3, 10
sigma_0_market, beta_market, upsilon_market, rho_market = 0.018, 0.55, 0.58,-0.34
K_swaption_offset = np.array([-300,-250,-200,-150,-100,-50,0,50,100,150,200,250,300])
N_swaption = len(K_swaption_offset)
R_swaption, S_swaption = fid.swap_rate_from_zcb_prices(0,T_n,T_N,"annual",T_caplet,p_caplet)
iv_swaption_market, K_swaption = np.zeros(N_swaption), np.zeros(N_swaption)
np.random.seed(1)
for n in range(0,N_swaption):
    K_swaption[n] = K_swaption_offset[n]/10000 + R_swaption
    iv_help = fid.sigma_sabr(K_swaption[n],T_n,R_swaption,sigma_0_market,beta_market,upsilon_market,rho_market)
    iv_swaption_market[n] = iv_help + iv_help/100*np.random.randn(1,1)
# print(f"Swaption market implied volatilities")
# print(np.round(iv_swaption_market,6))

T_swap = np.array([2,3,4,5,7,10,15,20,30])
swap_rate_market = np.zeros(len(T_swap))
for i, T in enumerate(T_swap):
    swap_rate_market[i], S = fid.swap_rate_from_zcb_prices(0,0,T_swap[i],"annual",T_star,p_star)
alpha_libor = 1/2
L_6M = (1-p_star[6])/(alpha_libor*p_star[6])
fra_rate_market = np.zeros([9])
alpha_fra = 1/2
for i in range(0,9):
    fra_rate_market[i] = (p_star[1+i] - p_star[1+i+6])/(alpha_fra*p_star[1+i+6])

EURIBOR_fixing = [{"id": 0,"instrument": "libor","maturity": 1/2, "rate":L_6M}]
fra_market = [{"id": 1,"instrument": "fra","exercise": 1/12,"maturity": 7/12, "rate": fra_rate_market[0]},
{"id": 2,"instrument": "fra","exercise": 2/12,"maturity": 8/12, "rate": fra_rate_market[1]},
{"id": 3,"instrument": "fra","exercise": 3/12,"maturity": 9/12, "rate": fra_rate_market[2]},
{"id": 4,"instrument": "fra","exercise": 4/12,"maturity": 10/12, "rate": fra_rate_market[3]},
{"id": 5,"instrument": "fra","exercise": 5/12,"maturity": 11/12, "rate": fra_rate_market[4]},
{"id": 6,"instrument": "fra","exercise": 6/12,"maturity": 12/12, "rate": fra_rate_market[5]},
{"id": 7,"instrument": "fra","exercise": 7/12,"maturity": 13/12, "rate": fra_rate_market[6]},
{"id": 8,"instrument": "fra","exercise": 8/12,"maturity": 14/12, "rate": fra_rate_market[7]},
{"id": 9,"instrument": "fra","exercise": 9/12,"maturity": 15/12, "rate": fra_rate_market[8]}]
swap_market = [{"id": 10,"instrument": "swap","maturity": 2, "rate": swap_rate_market[0], "float_freq": "semiannual", "fixed_freq": "annual","indices": []},
{"id": 11,"instrument": "swap","maturity": 3, "rate": swap_rate_market[1], "float_freq": "semiannual", "fixed_freq": "annual","indices": []},
{"id": 12,"instrument": "swap","maturity": 4, "rate": swap_rate_market[2], "float_freq": "semiannual", "fixed_freq": "annual","indices": []},
{"id": 13,"instrument": "swap","maturity": 5, "rate": swap_rate_market[3], "float_freq": "semiannual", "fixed_freq": "annual","indices": []},
{"id": 14,"instrument": "swap","maturity": 7, "rate": swap_rate_market[4], "float_freq": "semiannual", "fixed_freq": "annual","indices": []},
{"id": 15,"instrument": "swap","maturity": 10, "rate": swap_rate_market[5], "float_freq": "semiannual", "fixed_freq": "annual","indices": []},
{"id": 16,"instrument": "swap","maturity": 15, "rate": swap_rate_market[6], "float_freq": "semiannual", "fixed_freq": "annual","indices": []},
{"id": 17,"instrument": "swap","maturity": 20, "rate": swap_rate_market[7], "float_freq": "semiannual", "fixed_freq": "annual","indices": []},
{"id": 18,"instrument": "swap","maturity": 30, "rate": swap_rate_market[8], "float_freq": "semiannual", "fixed_freq": "annual","indices": []}]
data_zcb = EURIBOR_fixing + fra_market + swap_market

# interpolation_options = {"method":"linear","transition": "smoo"}
interpolation_options = {"method":"hermite","degree":3,"transition": "smooth"}
# interpolation_options = {"method":"nelson_siegel","transition": "smooth"}

# Problem 1a - Fitting a ZCB term structure to the market data.
mesh = 1/12
M = 360
T_fit, R_fit = fid.zcb_curve_fit(data_zcb,interpolation_options = interpolation_options)
T_inter = np.array([i*mesh for i in range(0,M+1)])
p_inter, R_inter, f_inter, T_inter = fid.zcb_curve_interpolate(T_inter,T_fit,R_fit,interpolation_options = interpolation_options)
R_output = fid.for_values_in_list_find_value_return_value([0.5,1,2,5,10,15,20,30],T_inter,R_inter)
print(f"Problem 1a - 6M,1Y,2Y,5Y,10Y,15Y,20Y,30Y spot rates from the fit: {R_output}")
r0 = R_inter[0]
alpha_floating_leg = 0.5
T_10Y_swap = np.array([i*alpha_floating_leg for i in range(0,21)])
p_10Y_swap = fid.for_values_in_list_find_value_return_value(T_10Y_swap,T_inter,p_inter)
L_6M = fid.forward_libor_rates_from_zcb_prices(T_10Y_swap,p_10Y_swap,horizon = 1)
R_10Y_swap, S_10Y_swap = fid.swap_rate_from_zcb_prices(0,0,10,"annual",T_10Y_swap,p_10Y_swap)
print(f"Problem 1e - 10Y par swap rate: {R_10Y_swap}")

# Problem 2a - Fitting a Vasicek model to the yield curve
param_0 = 0.025, 6, 0.25
sigma_vasicek = 0.02
result = minimize(fid.fit_vasicek_no_sigma_obj,param_0,method = 'nelder-mead',args = (sigma_vasicek,R_inter,T_inter),options={'xatol': 1e-20,'disp': False})
r0_vasicek, a_vasicek, b_vasicek = result.x
print(f"Vaseicek parameters: r0: {r0_vasicek}, a: {a_vasicek}, b: {b_vasicek}, sigma: {sigma_vasicek}, SSE: {result.fun}")
p_vasicek = fid.zcb_price_vasicek(r0_vasicek,a_vasicek,b_vasicek,sigma_vasicek,T_inter)
f_vasicek = fid.forward_rate_vasicek(r0_vasicek,a_vasicek,b_vasicek,sigma_vasicek,T_inter)
R_vasicek = fid.spot_rate_vasicek(r0_vasicek,a_vasicek,b_vasicek,sigma_vasicek,T_inter)

# Problem 2b - Fitting a Hull-White Extended Vasicek model to the yield curve
def fit_hwev_caplet_prices(param,price,strike_observed,T,p,scaling = 1):
    a, sigma = param
    caplet_price_fit = fid.caplet_prices_hwev(strike_observed,a,sigma,T,p)
    M = len(price)
    sse = 0
    for m in range(0,M):
        sse += scaling*(price[m] - caplet_price_fit[m])**2
    return sse

param_0 = 2.5, 0.018
result = minimize(fit_hwev_caplet_prices,param_0,method = 'nelder-mead',args = (caplet_price_market,strike_observed,T_10Y_swap,p_10Y_swap),options={'xatol': 1e-20,'disp': False})
a_hwev_fit, sigma_hwev_fit = result.x
print(f"HWEV parameters: a: {a_hwev_fit}, sigma: {sigma_hwev_fit}, SSE: {result.fun}")
caplet_price_fit = fid.caplet_prices_hwev(strike_observed,a_hwev_fit,sigma_hwev_fit,T_10Y_swap,p_10Y_swap)
sigma_market, sigma_fit = np.nan*np.ones(N_caplet), np.nan*np.ones(N_caplet)
for i in range(2,N_caplet):
    sigma_market[i] = fid.black_caplet_iv(caplet_price_market[i],T_10Y_swap[i],strike_observed,0.5,p_10Y_swap[i],L_6M[i],type = "call",prec = 1e-10)
    sigma_fit[i] = fid.black_caplet_iv(caplet_price_fit[i],T_10Y_swap[i],strike_observed,0.5,p_10Y_swap[i],L_6M[i],type = "call",prec = 1e-10)

# Problem 2c - Simulated trajectories of the Vasick and HWEV models
size_ci = 0.95
M_simul, T_simul = 500, 10
mesh_simul = T_simul/M_simul
t_simul = np.array([i*mesh_simul for i in range(0,M_simul+1)])
r_simul_vasicek = fid.simul_vasicek(r0_vasicek,a_vasicek,b_vasicek,sigma_vasicek,M_simul,T_simul,method = "euler")
mean_vasicek = fid.mean_vasicek(r0_vasicek, a_vasicek, b_vasicek, sigma_vasicek,t_simul)
lb_vasicek, ub_vasicek = fid.ci_vasicek(r0_vasicek, a_vasicek, b_vasicek, sigma_vasicek,t_simul,size_ci,type_ci = "two_sided")
f_simul, f_T_simul = fid.interpolate(t_simul,T_inter,f_inter,interpolation_options)
theta_hwev = fid.theta_hwev(t_simul,f_simul,f_T_simul,a_hwev,sigma_hwev)
r_simul_hwev = fid.simul_hwev(r0,t_simul,theta_hwev,a_hwev,sigma_hwev,method = "euler")
mean_hwev, var_hwev = fid.mean_var_hwev(a_hwev,sigma_hwev,t_simul,f_simul,f_T_simul)
lb_hwev, ub_hwev = fid.ci_hwev(a_hwev,sigma_hwev,t_simul,f_simul,f_T_simul,size_ci,type_ci = "two_sided")

# Problem 2d
strike_cap = 0.06
caplet_price_cap = fid.caplet_prices_hwev(strike_cap,a_hwev_fit,sigma_hwev_fit,T_10Y_swap,p_10Y_swap)
price_cap = sum(caplet_price_cap[2:])
premium_cap = alpha_floating_leg*price_cap/S_10Y_swap
print(f"price_cap: {10000*price_cap}, premium_cap: {10000*premium_cap}")
price_cap_3y7y = sum(caplet_price_cap[7:])
premium_cap_3y7y = alpha_floating_leg*price_cap/S_10Y_swap
print(f"3Y7Y price_cap: {10000*price_cap_3y7y}, premium_cap: {10000*premium_cap_3y7y}")

# Problem 3
T_n, T_N = 3, 10
beta = 0.55
R_swaption, S_swaption = fid.swap_rate_from_zcb_prices(0,T_n,T_N,"annual",T_10Y_swap,p_10Y_swap)
print(f"ATMF 3Y7Y par swap rate: {R_swaption}, accrual factor: {S_swaption}")
N_swaption = len(K_swaption_offset)
K_swaption = K_swaption_offset/10000 + R_swaption*np.ones(N_swaption)
price_swaption_market = np.zeros([N_swaption])
for i in range(0,N_swaption):
    price_swaption_market[i] = fid.black_swaption_price(iv_swaption_market[i],T_n,K_swaption[i],S_swaption,R_swaption)
print(f"Payer swaption with strike closest to K=0.06. strike: {K_swaption[7]}, price: {price_swaption_market[7]*10000} bps")
param_0 = 0.025, 0.48,-0.25
result = minimize(fid.fit_sabr_no_beta_obj,param_0,method = 'nelder-mead',args = (beta,iv_swaption_market,K_swaption,T_n,R_swaption),options={'xatol': 1e-8,'disp': False})
sigma_0, upsilon, rho = result.x
print(f"Parameters from the SABR fit where beta: {beta} are: sigma_0: {sigma_0}, upsilon: {upsilon}, rho: {rho}, SSE: {result.fun}")
iv_fit = np.zeros([N_swaption])
for i in range(0,N_swaption):
    iv_fit[i] = fid.sigma_sabr(K_swaption[i],T_n,R_swaption,sigma_0,beta,upsilon,rho)
# Intitial value of the Straddle
iv_payer_swaption = fid.sigma_sabr(K_swaption[8],T_n,R_swaption,sigma_0,beta,upsilon,rho)
price_payer_swaption = fid.black_swaption_price(iv_payer_swaption,T_n,K_swaption[8],S_swaption,R_swaption,type = "call")
iv_receiver_swaption = fid.sigma_sabr(K_swaption[4],T_n,R_swaption,sigma_0,beta,upsilon,rho)
price_receiver_swaption = fid.black_swaption_price(iv_receiver_swaption,T_n,K_swaption[4],S_swaption,R_swaption,type = "put")
print(f"Initially. Payer swaption: {price_payer_swaption*10000}, Receiver swaption: {price_receiver_swaption*10000}, Straddle: {price_payer_swaption*10000+price_receiver_swaption*10000}")
bps = 0.0001
# Par swap rate UP by 1 bps
iv_payer_swaption = fid.sigma_sabr(K_swaption[8],T_n,R_swaption + bps,sigma_0,beta,upsilon,rho)
price_payer_swaption = fid.black_swaption_price(iv_payer_swaption,T_n,K_swaption[8],S_swaption,R_swaption + bps,type = "call")
iv_receiver_swaption = fid.sigma_sabr(K_swaption[4],T_n,R_swaption + bps,sigma_0,beta,upsilon,rho)
price_receiver_swaption = fid.black_swaption_price(iv_receiver_swaption,T_n,K_swaption[4],S_swaption,R_swaption + bps,type = "put")
print(f"Par swap rate UP 1 bps. Payer swaption: {price_payer_swaption*10000}, Receiver swaption: {price_receiver_swaption*10000}, Straddle: {price_payer_swaption*10000+price_receiver_swaption*10000}")
# Par swap rate DOWN by 1 bps
iv_payer_swaption = fid.sigma_sabr(K_swaption[8],T_n,R_swaption - bps,sigma_0,beta,upsilon,rho)
price_payer_swaption = fid.black_swaption_price(iv_payer_swaption,T_n,K_swaption[8],S_swaption,R_swaption - bps,type = "call")
iv_receiver_swaption = fid.sigma_sabr(K_swaption[4],T_n,R_swaption - bps,sigma_0,beta,upsilon,rho)
price_receiver_swaption = fid.black_swaption_price(iv_receiver_swaption,T_n,K_swaption[4],S_swaption,R_swaption - bps,type = "put")
print(f"Par swap rate DOWN 1 bps. Payer swaption: {price_payer_swaption*10000}, Receiver swaption: {price_receiver_swaption*10000}, Straddle: {price_payer_swaption*10000+price_receiver_swaption*10000}")
# Volatility UP by 0.001
iv_payer_swaption = fid.sigma_sabr(K_swaption[8],T_n,R_swaption,sigma_0 + 0.001,beta,upsilon,rho)
price_payer_swaption = fid.black_swaption_price(iv_payer_swaption,T_n,K_swaption[8],S_swaption,R_swaption,type = "call")
iv_receiver_swaption = fid.sigma_sabr(K_swaption[4],T_n,R_swaption,sigma_0 + 0.001,beta,upsilon,rho)
price_receiver_swaption = fid.black_swaption_price(iv_receiver_swaption,T_n,K_swaption[4],S_swaption,R_swaption,type = "put")
print(f"Volatility 0.001 UP. Payer swaption: {price_payer_swaption*10000}, Receiver swaption: {price_receiver_swaption*10000}, Straddle: {price_payer_swaption*10000+price_receiver_swaption*10000}")
# Volatility DOWN by 0.001
iv_payer_swaption = fid.sigma_sabr(K_swaption[8],T_n,R_swaption,sigma_0 - 0.001,beta,upsilon,rho)
price_payer_swaption = fid.black_swaption_price(iv_payer_swaption,T_n,K_swaption[8],S_swaption,R_swaption,type = "call")
iv_receiver_swaption = fid.sigma_sabr(K_swaption[4],T_n,R_swaption,sigma_0 - 0.001,beta,upsilon,rho)
price_receiver_swaption = fid.black_swaption_price(iv_receiver_swaption,T_n,K_swaption[4],S_swaption,R_swaption,type = "put")
print(f"Volatility 0.001 DOWN. Payer swaption: {price_payer_swaption*10000}, Receiver swaption: {price_receiver_swaption*10000}, Straddle: {price_payer_swaption*10000+price_receiver_swaption*10000}")

# problem 5
def mean_var(x0,a,b,sigma,y0,gamma,phi,T):
    N = len(T)
    mean = np.zeros(N)
    var = np.zeros(N)
    for n, t in enumerate(T):
        mean[n] = x0*np.exp(-gamma*T[n]) + y0*np.exp(-a*T[n]) + b/a*(1-np.exp(-a*T[n]))
        var[n] = phi**2/(2*gamma)*(1-np.exp(-2*gamma*T[n])) + sigma**2/(2*a)*(1-np.exp(-2*a*T[n]))
    return mean, var

x0, gamma, phi = 0, 32, 0.03
y0, a, b, sigma = 0.03, 0.5, 0.025, 0.015
M = 1000
T_st = 1
T_lt = 10
size_ci = 0.95

z = norm.ppf(size_ci + 0.5*(1-size_ci),0,1)
delta_st = T_st/M
t_simul_st = np.array([i*delta_st for i in range(0,M+1)])
X_st = fid.simul_vasicek(x0,gamma,0,phi,M,T_st)
Y_st = fid.simul_vasicek(y0,a,b,sigma,M,T_st)
r_st = X_st + Y_st
mean_st, var_st = mean_var(x0,a,b,sigma,y0,gamma,phi,t_simul_st)
lb_st, ub_st = mean_st - z*np.sqrt(var_st), mean_st + z*np.sqrt(var_st)

np.random.seed(2)
delta_lt = T_lt/M
t_simul_lt = np.array([i*delta_lt for i in range(0,M+1)])
X_lt = fid.simul_vasicek(x0,gamma,0,phi,M,T_lt)
Y_lt = fid.simul_vasicek(y0,a,b,sigma,M,T_lt)
r_lt = X_lt + Y_lt
mean_lt, var_lt = mean_var(x0,a,b,sigma,y0,gamma,phi,t_simul_lt)
lb_lt, ub_lt = mean_lt - z*np.sqrt(var_lt), mean_lt + z*np.sqrt(var_lt)
print(f"CI of r_1: ({lb_lt[100]},{ub_lt[100]}), CI of r_10: ({lb_lt[1000]},{ub_lt[1000]}).")

# PLot of the fitted ZCB term structures of spot and forward rates
fig = plt.figure(constrained_layout=False, dpi = 300, figsize = (5,3))
fig.suptitle(f"Calibrated Zero Coupon Spot and Forward Rates", fontsize = 10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = [0,1,2,3,4,5,7,10,15,20,30]
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]+-0.2,xticks[-1]+0.2])
plt.xlabel(f"Maturity",fontsize = 6)
ax.set_yticks([0,0.02,0.04,0.06,0.08])
ax.set_yticklabels([0,0.02,0.04,0.06,0.08],fontsize = 6)
ax.set_ylim([0,0.0825])
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
p1 = ax.scatter(T_inter[0:], R_inter[0:], s = 1, color = 'black', marker = ".",label="Spot rates")
p2 = ax.scatter(T_inter[0:], f_inter[0:], s = 1, color = 'red', marker = ".",label="forward rates")
plots = [p1,p2]
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="lower right",fontsize = 6)
bbox = {"facecolor": (1,1,1,0.8),"edgecolor": (0.7,0.7,0.7,0.5),"boxstyle": "Round"}
if interpolation_options["method"] == "hermite":
    ax.text(0.32,0.0032,f" method: {interpolation_options['method']} \n degree: {interpolation_options['degree']} \n transition: {interpolation_options['transition']}", fontsize = 6,linespacing = 1.7, bbox = bbox)
else:
    ax.text(0.32,0.0032,f" method: {interpolation_options['method']} \n transition: {interpolation_options['transition']}", fontsize = 6,linespacing = 1.7, bbox = bbox)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/1a_zcb_term_structure.pdf")
# plt.show()

# Plot of 6M forward Euribor rates and the 10Y par swap rate
fig = plt.figure(constrained_layout=False, dpi = 300, figsize = (5,3))
fig.suptitle(f"6M forward Euribor Rates and the 10Y Par Swap Rate", fontsize = 10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = np.array([0,2,4,6,8,10])
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]+-0.2,xticks[-1]+0.2])
plt.xlabel(f"Maturity",fontsize = 6)
ax.set_yticks([0,0.02,0.04,0.06,0.08])
ax.set_yticklabels([0,0.02,0.04,0.06,0.08],fontsize = 6)
ax.set_ylim([0,0.0825])
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
p1 = ax.scatter(T_10Y_swap, L_6M, s = 2, color = 'black', marker = ".",label="6M Forward Euribor Rates")
p2 = ax.axhline(y=R_10Y_swap, linewidth = 1.5,color = 'red',label="10Y Par Swap Rate")
plots = [p1,p2]
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="lower right",fontsize = 6)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/1e_forward_euribor_rates.pdf")
# plt.show()

# Plot of Calibrated ZCB Spot Rates Fitted Using Vasicek
fig = plt.figure(constrained_layout=False, dpi = 300, figsize = (5,3))
fig.suptitle(f"Calibrated ZCB Spot Rates Fitted Using Vasicek", fontsize = 10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = [0,1,2,3,4,5,7,10,15,20,30]
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]+-0.2,xticks[-1]+0.2])
plt.xlabel(f"Maturity",fontsize = 6)
ax.set_yticks([0,0.02,0.04,0.06,0.08])
ax.set_yticklabels([0,0.02,0.04,0.06,0.08],fontsize = 6)
ax.set_ylim([0,0.0825])
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
p1 = ax.scatter(T_inter[0:], R_inter[0:], s = 1, color = 'black', marker = ".",label="Spot Rates")
p2 = ax.scatter(T_inter, R_vasicek, s = 1, color = 'red', marker = ".",label="Vasicek Fitted Spot Rates")
plots = [p1,p2]
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="lower right",fontsize = 6)
bbox = {"facecolor": (1,1,1,0.8),"edgecolor": (0.7,0.7,0.7,0.5),"boxstyle": "Round"}
if interpolation_options["method"] == "hermite":
    ax.text(0.32,0.0032,f" method: {interpolation_options['method']} \n degree: {interpolation_options['degree']} \n transition: {interpolation_options['transition']}", fontsize = 6,linespacing = 1.7, bbox = bbox)
else:
    ax.text(0.32,0.0032,f" method: {interpolation_options['method']} \n transition: {interpolation_options['transition']}", fontsize = 6,linespacing = 1.7, bbox = bbox)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/2a_zcb_term_structure_and_vasicek.pdf")
# plt.show()

# Plot of fitted and observed caplet implied volatility
fig = plt.figure(constrained_layout=False, dpi = 300, figsize = (5,3))
fig.suptitle(f"Market and Fitted Caplet Implied Volatilities", fontsize = 10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = np.array([0,2,4,6,8,10])
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]+-0.2,xticks[-1]+0.2])
plt.xlabel(f"Maturity",fontsize = 6)
ax.set_yticks([0,0.02,0.04,0.06,0.08,0.1,0.12])
ax.set_yticklabels([0,0.02,0.04,0.06,0.08,0.1,0.12],fontsize = 6)
ax.set_ylim([0,0.1225])
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
p1 = ax.scatter(T_10Y_swap, sigma_market, s = 6, color = 'black', marker = ".",label="IV from Market Caplet Prices")
p2 = ax.scatter(T_10Y_swap, sigma_fit, s = 2, color = 'red', marker = ".",label="IV from Fitted Caplet Prices")
plots = [p1,p2]
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="lower right",fontsize = 6)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/2b_caplet_iv.pdf")
# plt.show()

# PLot of simulated short rates in the Vasicek model
fig = plt.figure(constrained_layout=False,dpi=300,figsize=(5,3))
fig.suptitle(f"Simulated Short Rate in the Fitted Vasicek Model",fontsize=10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = [0,2,4,6,8,10]
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]-0.01,xticks[-1]+0.01])
plt.xlabel(f"Time",fontsize = 7)
yticks1 = [0,0.02,0.04,0.06,0.08,0.1]
ax.set_yticks(yticks1)
ax.set_yticklabels(yticks1,fontsize = 6)
ax.set_ylim([yticks1[0],yticks1[-1] + (yticks1[-1]-yticks1[0])*0.02])
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
ax.set_ylabel(f"Short rate",fontsize = 7)
p1 = ax.scatter(t_simul, mean_vasicek, s = 1, color = 'blue', marker = ".",label=f"Mean")
p2 = ax.scatter(t_simul, lb_vasicek, s = 1, color = 'red', marker = ".",label=f"Lower {size_ci} CB")
p3 = ax.scatter(t_simul, ub_vasicek, s = 1, color = 'red', marker = ".",label=f"Upper {size_ci} CB")
p4 = ax.scatter(t_simul, r_simul_vasicek, s = 1, color = 'black', marker = ".",label="Simulated short rate")
plots = [p1,p2,p3,p4]
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="upper right",fontsize = 5)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/2c_vasicek_simulation.pdf")
# plt.show()

# PLot of simulated short rates in the Hull-White Extended Vasicek model
fig = plt.figure(constrained_layout=False,dpi=300,figsize=(5,3))
fig.suptitle(f"Simulated Short Rate in the Fittted HWEV Model",fontsize=10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = [0,2,4,6,8,10]
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]-0.01,xticks[-1]+0.01])
plt.xlabel(f"Time",fontsize = 7)
yticks1 = [0,0.02,0.04,0.06,0.08,0.1]
ax.set_yticks(yticks1)
ax.set_yticklabels(yticks1,fontsize = 6)
ax.set_ylim([yticks1[0],yticks1[-1] + (yticks1[-1]-yticks1[0])*0.02])
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
ax.set_ylabel(f"Short rate",fontsize = 7)
p1 = ax.scatter(t_simul, mean_hwev, s = 1, color = 'blue', marker = ".",label=f"Mean")
p2 = ax.scatter(t_simul, lb_hwev, s = 1, color = 'red', marker = ".",label=f"Lower {size_ci} CB")
p3 = ax.scatter(t_simul, ub_hwev, s = 1, color = 'red', marker = ".",label=f"Upper {size_ci} CB")
p4 = ax.scatter(t_simul, r_simul_hwev, s = 1, color = 'black', marker = ".",label="Simulated short rate")
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="upper right",fontsize = 5)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/2c_hwev_simulation.pdf")
# plt.show()

# Plot of swaption market implied volatilities
fig = plt.figure(constrained_layout=False, dpi = 300, figsize = (5,3))
fig.suptitle(f"Market and Fitted Swaption Implied Volatilities", fontsize = 10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = K_swaption_offset
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]-10,xticks[-1]+10])
plt.xlabel(f"Strike offset",fontsize = 7)
ax.set_yticks([0,0.1,0.2,0.3,0.4])
ax.set_yticklabels([0,0.1,0.2,0.3,0.4],fontsize = 6)
ax.set_ylim([0,0.408])
ax.set_ylabel(f"Implied volatility",fontsize = 7)
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
p1 = ax.scatter(K_swaption_offset, iv_swaption_market, s = 6, color = 'black', marker = ".",label="IV market")
p2 = ax.scatter(K_swaption_offset, iv_fit, s = 2, color = 'red', marker = ".",label="IV fit")
plots = [p1,p2]
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="upper right",fontsize = 5)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/3a_swaption_iv_fit.pdf")
# plt.show()

# PLot of Short term fluctuations
fig = plt.figure(constrained_layout=False,dpi=300,figsize=(5,3))
fig.suptitle(f"Simulated Spot Rates up to T=1",fontsize=10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = np.array([0,0.2,0.4,0.6,0.8,1])
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]-0.02*(xticks[-1]-xticks[0]),xticks[-1]+0.02*(xticks[-1]-xticks[0])])
plt.xlabel(f"Time",fontsize = 7)
yticks = [-0.02,0,0.02,0.04,0.06,0.08,0.1]
ax.set_yticks(yticks)
ax.set_yticklabels(yticks,fontsize = 6)
ax.set_ylim([yticks[0],yticks[-1] + (yticks[-1]-yticks[0])*0.02])
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
ax.set_ylabel(f"Short rate",fontsize = 7)
p1 = ax.scatter(t_simul_st, mean_st, s = 0.25, color = 'black', marker = ".",label=f"Mean")
p2 = ax.plot(t_simul_st, lb_st, color = 'black',linestyle = "dashdot", linewidth = 1,label=f"Lower 95% CI bound")
p3 = ax.plot(t_simul_st, ub_st, color = 'black',linestyle = "dashdot", linewidth = 1,label=f"Upper 95% CI bound")
p4 = ax.scatter(t_simul_st, X_st, s = 1, color = 'green', marker = ".",label=f"X")
p5 = ax.scatter(t_simul_st, Y_st, s = 1, color = 'blue', marker = ".",label=f"Y")
p6 = ax.scatter(t_simul_st, r_st, s = 1, color = 'red', marker = ".",label=f"short rate")
plots = [p1,p2[0],p3[0],p4,p5,p6]
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="upper left",fontsize = 5)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/5c_st.pdf")
# plt.show()

# PLot of long term fluctuations
fig = plt.figure(constrained_layout=False,dpi=300,figsize=(5,3))
fig.suptitle(f"Simulated Spot Rates up to T=10",fontsize=10)
gs = fig.add_gridspec(nrows=1,ncols=1,left=0.12,bottom=0.2,right=0.88,top=0.90,wspace=0,hspace=0)
ax = fig.add_subplot(gs[0,0])
xticks = np.array([0,2,4,6,8,10])
ax.set_xticks(xticks)
ax.set_xticklabels(xticks,fontsize = 6)
ax.set_xlim([xticks[0]-0.02*(xticks[-1]-xticks[0]),xticks[-1]+0.02*(xticks[-1]-xticks[0])])
plt.xlabel(f"Time",fontsize = 7)
yticks = [-0.02,0,0.02,0.04,0.06,0.08,0.1]
ax.set_yticks(yticks)
ax.set_yticklabels(yticks,fontsize = 6)
ax.set_ylim([yticks[0],yticks[-1] + (yticks[-1]-yticks[0])*0.02])
plt.grid(axis = 'y', which='major', color=(0.7,0.7,0.7,0), linestyle='--')
ax.set_ylabel(f"Short rate",fontsize = 7)
p1 = ax.scatter(t_simul_lt, mean_lt, s = 0.25, color = 'black', marker = ".",label=f"Mean")
p2 = ax.plot(t_simul_lt, lb_lt, color = 'black',linestyle = "dashdot", linewidth = 1,label=f"Lower 95% CI bound")
p3 = ax.plot(t_simul_lt, ub_lt, color = 'black',linestyle = "dashdot", linewidth = 1,label=f"Upper 95% CI bound")
p4 = ax.scatter(t_simul_lt, X_lt, s = 1, color = 'green', marker = ".",label=f"X")
p5 = ax.scatter(t_simul_lt, Y_lt, s = 1, color = 'blue', marker = ".",label=f"Y")
p6 = ax.scatter(t_simul_lt, r_lt, s = 1, color = 'red', marker = ".",label=f"Short rate")
plots = [p1,p2[0],p3[0],p4,p5,p6]
labels = [item.get_label() for item in plots]
ax.legend(plots,labels,loc="upper left",fontsize = 5)
# fig.savefig("C:/Jacob/Uni_of_CPH/FID/FID_E2024/final_exam_january/5c_lt.pdf")
# plt.show()
