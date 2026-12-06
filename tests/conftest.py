import ipaddress
import socket

import numpy as np
import pytest

_LOOPBACK_NAMES = {"localhost", "localhost.localdomain", "testserver"}


_OWN_NAMES = {socket.gethostname().lower()}  # this machine, e.g. provenance asks for its own name


def _is_loopback(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode(errors="replace")
    if str(host).lower() in _LOOPBACK_NAMES | _OWN_NAMES:
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def no_outside_network(monkeypatch):
    """Tests must never reach LDT's broker, the instrument's hardware or the internet, on a
    developer's machine on the VPN or anywhere else. Connecting to, or resolving, anything but
    this machine is refused, and the test that tried fails at teardown even if the code under test
    swallowed the error. A test that needs a connection fakes it."""
    attempts: list[str] = []

    def refuse(what):
        attempts.append(what)
        raise OSError(f"tests may not reach outside this machine: {what}")

    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address[0]):
            refuse(f"connect {address[0]}:{address[1]}")
        return real_connect(self, address)

    def connect_ex(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address[0]):
            refuse(f"connect {address[0]}:{address[1]}")
        return real_connect_ex(self, address)

    real_getaddrinfo, real_gethostbyname = socket.getaddrinfo, socket.gethostbyname

    def getaddrinfo(host, *args, **kwargs):
        if host is not None and not _is_loopback(host):
            refuse(f"look up {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    def gethostbyname(host):
        if not _is_loopback(host):
            refuse(f"look up {host}")
        return real_gethostbyname(host)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
    yield attempts
    assert not attempts, f"the test tried to reach outside this machine: {sorted(set(attempts))}"



def make_synthetic_image(
    shape: tuple[int, int] = (256, 256),
    n_stars: int = 15,
    sky: float = 100.0,
    sky_noise: float = 5.0,
    star_flux: float = 2000.0,
    fwhm: float = 3.0,
    seed: int = 42,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Return a synthetic image and the injected star positions."""
    rng = np.random.default_rng(seed)
    image = rng.normal(sky, sky_noise, shape)
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    positions: list[tuple[float, float]] = []
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    margin = 20
    for _ in range(n_stars):
        x = rng.uniform(margin, shape[1] - margin)
        y = rng.uniform(margin, shape[0] - margin)
        image = image + star_flux * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
        positions.append((float(x), float(y)))
    return image, positions


@pytest.fixture
def synthetic_image() -> tuple[np.ndarray, list[tuple[float, float]]]:
    return make_synthetic_image()
