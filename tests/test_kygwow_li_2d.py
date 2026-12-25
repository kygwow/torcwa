"""kygwow fork: Li factorization for 2-D patterns (factorization='li_xy' and 'normal_vector')."""

import math

import pytest
import torch

import torcwa

WAVELENGTH = 470e-9
PERIOD = 500e-9
EPS_SI = (4.6 + 0.1j) ** 2
EPS_REAL = 4.6 ** 2 + 0j  # normal_vector takes lossless layers only
CODES = ["pp", "sp", "ps", "ss"]
N = 256


def _grid(n=N):
    c = (torch.arange(n, dtype=torch.float64) - n // 2) / n
    return torch.meshgrid(c, c, indexing="ij")


def _square(eps_fill=EPS_SI, half_x=64, half_y=64):
    x, y = _grid()
    inside = (torch.abs(x) * N <= half_x) & (torch.abs(y) * N <= half_y)
    return torch.where(inside, torch.tensor(eps_fill, dtype=torch.complex128), torch.tensor(1.0 + 0j, dtype=torch.complex128))


def _disk(eps_fill=EPS_REAL):
    x, y = _grid()
    r = torch.sqrt(x ** 2 + y ** 2)
    eps = torch.where(r < 0.25, torch.tensor(eps_fill, dtype=torch.complex128), torch.tensor(1.0 + 0j, dtype=torch.complex128))
    angle = torch.atan2(y, x)
    return eps, (torch.cos(angle), torch.sin(angle))


def _solve(eps, order, theta_deg=30.0, azimuth_deg=30.0, factorization="laurent", substrate=EPS_SI, normal=None, thickness=100e-9,
           dtype=torch.complex128):
    sim = torcwa.rcwa(freq=1 / WAVELENGTH, order=order, L=[PERIOD, PERIOD], dtype=dtype, device=torch.device("cpu"))
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=substrate)
    sim.set_incident_angle(math.radians(theta_deg), math.radians(azimuth_deg))
    sim.add_layer(thickness, eps=eps, factorization=factorization, normal=normal)
    sim.solve_global_smatrix()
    return sim


def _r00(sim):
    return torch.stack([sim.S_parameters([[0, 0]], port="reflection", polarization=c, power_norm=False)[0] for c in CODES])


@pytest.mark.parametrize("axis", ["x", "y"])
def test_li_xy_reduces_to_li_on_lines(axis):
    # Lines sampled along both axes, conical incidence, orders kept along both axes.
    eps = _square(half_y=N) if axis == "x" else _square(half_x=N)
    a = _r00(_solve(eps, [4, 3], factorization="li_" + axis))
    b = _r00(_solve(eps, [4, 3], factorization="li_xy"))
    assert torch.max(torch.abs(a - b)) < 1e-10


def test_normal_vector_reduces_to_li_on_lines():
    eps = _square(EPS_REAL, half_y=N)
    one, zero = torch.ones(N, N), torch.zeros(N, N)
    a = _r00(_solve(eps, [6, 1], factorization="li_x"))
    b = _r00(_solve(eps, [6, 1], factorization="normal_vector", normal=(one, zero)))
    assert torch.max(torch.abs(a - b)) < 1e-10


def test_li_xy_follows_a_quarter_turn():
    # Rectangle with unequal sides and unequal orders: catches x/y index mistakes.
    a = _r00(_solve(_square(half_x=40, half_y=70), [5, 3], 30.0, 20.0, "li_xy"))
    b = _r00(_solve(_square(half_x=70, half_y=40), [3, 5], 30.0, 110.0, "li_xy"))
    assert torch.max(torch.abs(a - b)) < 1e-10


def test_li_xy_converges_faster_on_a_square():
    eps = _square()
    ref = _r00(_solve(eps, [10, 10], factorization="li_xy"))
    li = torch.max(torch.abs(_r00(_solve(eps, [6, 6], factorization="li_xy")) - ref))
    laurent = torch.max(torch.abs(_r00(_solve(eps, [6, 6])) - ref))
    assert li < laurent / 5


def test_normal_vector_converges_faster_on_a_disk():
    eps, normal = _disk()
    ref = _r00(_solve(eps, [10, 10], factorization="normal_vector", normal=normal))
    nv = torch.max(torch.abs(_r00(_solve(eps, [6, 6], factorization="normal_vector", normal=normal)) - ref))
    laurent = torch.max(torch.abs(_r00(_solve(eps, [6, 6])) - ref))
    assert nv < laurent / 5


@pytest.mark.parametrize("factorization", ["li_xy", "normal_vector"])
def test_lossless_power_is_conserved(factorization):
    eps, normal = _disk(eps_fill=2.25 ** 2 + 0j)
    normal = normal if factorization == "normal_vector" else None
    m = 4
    sim = _solve(eps, [m, m], factorization=factorization, substrate=1.5 ** 2 + 0j, normal=normal)
    orders = [[i, j] for i in range(-m, m + 1) for j in range(-m, m + 1)]
    for inc in "ps":
        assert abs(_power(sim, orders, inc) - 1.0) < 1e-8


def _power(sim, orders, inc):
    total = 0.0
    for port in ("reflection", "transmission"):
        for out in "ps":
            amplitude = sim.S_parameters(orders, port=port, polarization=out + inc, power_norm=True)
            assert torch.isfinite(amplitude[orders.index([0, 0])])
            total += float(torch.sum(torch.abs(torch.nan_to_num(amplitude)) ** 2))
    return total


def test_absorbing_and_metallic_layers():
    # The symmetrized normal-vector rule gave R + T of 1.0 to 2.3 on this passive metal disk; li_xy stays passive.
    eps, normal = _disk(eps_fill=-6 + 0.1j)
    for m in (3, 5):
        orders = [[i, j] for i in range(-m, m + 1) for j in range(-m, m + 1)]
        sim = _solve(eps, [m, m], 21.8, 24.1, "li_xy", substrate=2.25 + 0j)
        assert all(0.0 < _power(sim, orders, inc) < 1.0 for inc in "ps")
    for bad in (-6 + 0.1j, -6 + 0j, 4 + 0.8j):
        with pytest.raises(ValueError, match="lossless"):
            _solve(_disk(eps_fill=bad)[0], [2, 2], factorization="normal_vector", normal=normal)


def test_normal_sign_does_not_matter():
    eps, (nx, ny) = _disk()
    a = _r00(_solve(eps, [4, 4], factorization="normal_vector", normal=(nx, ny)))
    b = _r00(_solve(eps, [4, 4], factorization="normal_vector", normal=(-nx, -ny)))
    assert torch.equal(a, b)


@pytest.mark.parametrize("factorization", ["li_xy", "normal_vector"])
def test_gradient_matches_finite_difference(factorization):
    normal = _disk()[1] if factorization == "normal_vector" else None
    mask = (_disk(eps_fill=2.0)[0].real > 1.5).to(torch.complex128)

    def value(n):
        eps = 1.0 + mask * ((n + (0.0 if normal else 0.1j)) ** 2 - 1.0)
        return torch.abs(_r00(_solve(eps, [3, 3], factorization=factorization, normal=normal))[0]) ** 2

    n = torch.tensor(4.6, dtype=torch.float64, requires_grad=True)
    grad, = torch.autograd.grad(value(n), n)
    fd = (value(4.6 + 1e-6) - value(4.6 - 1e-6)) / 2e-6
    assert abs(grad - fd) < 1e-5 * abs(fd)


def test_normal_argument_is_checked():
    eps, normal = _disk()
    with pytest.raises(ValueError, match="normal"):
        _solve(eps, [2, 2], factorization="normal_vector")
    with pytest.raises(ValueError, match="normal"):
        _solve(eps, [2, 2], factorization="li_xy", normal=normal)
    with pytest.raises(ValueError, match="shape"):
        _solve(eps, [2, 2], factorization="normal_vector", normal=(normal[0][:-1], normal[1][:-1]))
    zero = torch.zeros_like(normal[0])
    for bad in ((zero, zero), (2 * normal[0], 2 * normal[1]), (normal[0] * math.nan, normal[1])):
        with pytest.raises(ValueError, match="unit length"):
            _solve(eps, [2, 2], factorization="normal_vector", normal=bad)
    with pytest.raises(ValueError, match="real"):
        _solve(eps, [2, 2], factorization="normal_vector", normal=(normal[0] + 0j, normal[1]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normal_vector_takes_a_real_grid(dtype):
    eps, normal = _disk()
    single = dtype == torch.float32
    a = _r00(_solve(eps.real.to(dtype), [2, 2], factorization="normal_vector", normal=normal,
                    dtype=torch.complex64 if single else torch.complex128))
    b = _r00(_solve(eps, [2, 2], factorization="normal_vector", normal=normal))
    assert torch.max(torch.abs(a - b)) < (1e-4 if single else 1e-12)


@pytest.mark.parametrize("factorization", ["li_x", "normal_vector"])
def test_a_refused_layer_leaves_no_trace(factorization):
    metal, normal = _disk(eps_fill=-6 + 0.1j)
    sim = torcwa.rcwa(freq=1 / WAVELENGTH, order=[2, 2], L=[PERIOD, PERIOD], dtype=torch.complex128, device=torch.device("cpu"))
    sim.add_input_layer(eps=1.0)
    sim.set_incident_angle(0.3, 0.2)
    with pytest.raises(ValueError):
        sim.add_layer(1e-7, eps=metal, factorization=factorization, normal=normal if factorization == "normal_vector" else None)
    assert (sim.layer_N, len(sim.eps_conv), len(sim.mu_conv), len(sim.thickness)) == (0, 0, 0, 0)
    good = _disk()[0]
    sim.add_layer(1e-7, eps=good, factorization="li_xy")
    assert torch.equal(sim.eps_conv[0], sim._material_conv(good))


def test_normal_vector_on_a_uniform_absorbing_grid_equals_the_film():
    eps = torch.full((32, 32), 4 + 0.8j, dtype=torch.complex128)
    normal = (torch.ones(32, 32), torch.zeros(32, 32))
    a = _r00(_solve(eps, [1, 1], factorization="normal_vector", normal=normal))
    assert torch.max(torch.abs(a - _r00(_solve(4 + 0.8j, [1, 1])))) < 1e-12


@pytest.mark.parametrize("bad", [
    dict(eps=3.0, mu=torch.ones(2, 2, dtype=torch.complex128), factorization="li_y"),  # mu grid too small
    dict(eps=torch.zeros(16, 16, dtype=torch.complex128)),  # singular eps, fails after the layer is counted
])
def test_any_failed_layer_restores_the_simulation(bad):
    def start():
        sim = torcwa.rcwa(freq=1 / WAVELENGTH, order=[2, 2], L=[PERIOD, PERIOD], dtype=torch.complex128, device=torch.device("cpu"))
        sim.add_input_layer(eps=1.0)
        sim.set_incident_angle(0.3, 0.2)
        sim.add_layer(5e-8, eps=_disk()[0], factorization="li_xy")
        return sim

    def lists(sim):
        return {k: len(v) for k, v in vars(sim).items() if isinstance(v, list)}, sim.layer_N

    sim, fresh = start(), start()
    before = lists(sim)
    with pytest.raises(Exception):
        sim.add_layer(1e-7, **bad)
    assert lists(sim) == before
    for s in (sim, fresh):
        s.add_layer(1e-7, eps=2.0)
        s.solve_global_smatrix()
    assert lists(sim) == lists(fresh)
    assert all(torch.equal(a, b) for a, b in zip(sim.S, fresh.S))
    assert torch.equal(sim.return_layer(1)[0], fresh.return_layer(1)[0])


def test_normals_are_checked_on_uniform_grids_too():
    eps = torch.full((16, 16), 2.0 + 0j, dtype=torch.complex128)
    with pytest.raises(ValueError, match="unit length"):
        _solve(eps, [1, 1], factorization="normal_vector", normal=(torch.zeros(16, 16), torch.zeros(16, 16)))
