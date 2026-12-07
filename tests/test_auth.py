"""Tests for GitHub credential handling."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from custom_components.github_copilot.auth import (
    OAuthError,
    async_get_account_id,
    poll_for_device_token,
    refresh_oauth_token,
    request_device_code,
    validate_enterprise_host,
    validate_pat,
)
from custom_components.github_copilot.const import (
    AUTH_METHOD_OAUTH,
    AUTH_METHOD_PAT,
    CONF_ACCESS_TOKEN,
    CONF_ACCESS_TOKEN_EXPIRES_AT,
    CONF_ACCOUNT_ID,
    CONF_AUTH_METHOD,
    CONF_GITHUB_HOST,
    CONF_MODEL_BILLING,
    CONF_OAUTH_CLIENT_ID,
    CONF_REFRESH_TOKEN,
    OAUTH_CLIENT_ID,
    OAUTH_SCOPE,
)


def test_oauth_app_is_configured_for_expiring_tokens() -> None:
    assert OAUTH_CLIENT_ID.startswith("Ov23")
    assert "offline_access" in OAUTH_SCOPE.split()


def test_validate_pat_rejects_classic_token() -> None:
    with pytest.raises(ValueError, match="Classic"):
        validate_pat("ghp_example")


def test_validate_pat_trims_input() -> None:
    assert validate_pat("  github_pat_example  ") == "github_pat_example"


def test_validate_pat_rejects_empty_value() -> None:
    with pytest.raises(ValueError, match="Enter"):
        validate_pat("  ")


class _Response:
    status = 200

    def __init__(self, payload: Mapping[str, str | int]) -> None:
        self.payload = payload

    async def __aenter__(self) -> _Response:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    async def json(self) -> Mapping[str, str | int]:
        return self.payload


class _Session:
    def __init__(self, *payloads: dict[str, str]) -> None:
        self.payloads = list(payloads)

    def post(self, *_: object, **__: object) -> _Response:
        return _Response(self.payloads.pop(0))


@pytest.mark.asyncio
async def test_device_code_request_validates_and_normalizes_response() -> None:
    payload = await request_device_code(
        _Session(
            {
                "device_code": "opaque-code",
                "user_code": "ABCD-1234",
                "verification_uri": "https://github.com/login/device",
                "expires_in": "900",
            }
        ),
        "public-client-id",
    )

    assert payload["expires_in"] == 900
    assert payload["interval"] == 5


@pytest.mark.asyncio
async def test_device_code_request_rejects_untrusted_verification_url() -> None:
    with pytest.raises(OAuthError, match="unexpected"):
        await request_device_code(
            _Session(
                {
                    "device_code": "opaque-code",
                    "user_code": "ABCD-1234",
                    "verification_uri": "https://github.com.attacker.invalid/device",
                    "expires_in": "900",
                }
            ),
            "public-client-id",
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://tenant.ghe.com",
        "tenant.ghe.com/org",
        "https://api.tenant.ghe.com",
        "tenant.ghe.com:443",
        "tenant.ghe.com.example.org",
        "https://tenant.ghe.com@other.ghe.com",
        "https://tenant.ghe.com?x=1",
        "https://tenant.ghe.com/#fragment",
        "ghe.com",
        "github.com",
    ],
)
def test_enterprise_host_rejects_non_tenant_origins(url):
    with pytest.raises(ValueError):
        validate_enterprise_host(url)


async def test_enterprise_credential_requests_use_only_the_tenant():
    host = validate_enterprise_host(" HTTPS://Tenant.GHE.com/ ")
    device = {
        "device_code": "code",
        "user_code": "ABCD",
        "verification_uri": f"https://{host}/login/device",
        "expires_in": "60",
    }
    token = {"access_token": "access", "expires_in": "28800"}
    identity = _Response({"id": 123})
    session = SimpleNamespace(
        get=Mock(return_value=identity),
        post=Mock(side_effect=[_Response(device), _Response(token), _Response(token)]),
    )
    await request_device_code(session, "tenant-client", host=host)
    await poll_for_device_token(
        session,
        client_id="tenant-client",
        device_code="code",
        expires_in=60,
        interval=1,
        sleep=_immediate_sleep,
        monotonic=_clock(),
        host=host,
    )
    await refresh_oauth_token(
        session, client_id="tenant-client", refresh_token="refresh", host=host
    )
    assert await async_get_account_id(session, "access", host=host) == "123"
    assert [call.args[0] for call in session.post.call_args_list] == [
        "https://tenant.ghe.com/login/device/code",
        "https://tenant.ghe.com/login/oauth/access_token",
        "https://tenant.ghe.com/login/oauth/access_token",
    ]
    assert session.get.call_args.args == ("https://api.tenant.ghe.com/user",)
    assert all(
        call.kwargs["allow_redirects"] is False
        for call in [*session.post.call_args_list, session.get.call_args]
    )
    with pytest.raises(OAuthError, match="unexpected verification URL"):
        await request_device_code(
            _Session(device), "other-client", host="other.ghe.com"
        )


async def test_oauth_refresh_rejects_redirect_without_consuming_response():
    response = _Response({})
    response.status = 307
    response.json = AsyncMock()
    session = SimpleNamespace(post=Mock(return_value=response))
    with pytest.raises(OAuthError, match="redirected"):
        await refresh_oauth_token(
            session, client_id="client", refresh_token="refresh", host="tenant.ghe.com"
        )
    response.json.assert_not_awaited()


@pytest.mark.asyncio
async def test_device_flow_honors_slow_down_and_returns_tokens() -> None:
    sleeps: list[float] = []
    ticks = iter([0.0, 0.0, 5.0, 5.0])

    async def sleep(duration: float) -> None:
        sleeps.append(duration)

    payload = await poll_for_device_token(
        _Session(
            {"error": "authorization_pending"},
            {"error": "slow_down", "interval": "11"},
            {
                "access_token": "gho_access",
                "refresh_token": "ghr_refresh",
                "expires_in": "28800",
            },
        ),
        client_id="public-client-id",
        device_code="opaque-device-code",
        expires_in=60,
        interval=5,
        sleep=sleep,
        monotonic=lambda: next(ticks, 6.0),
    )

    assert payload["access_token"] == "gho_access"
    assert payload["refresh_token"] == "ghr_refresh"
    assert len(sleeps) == 3
    assert sleeps[0] == 5
    assert sleeps[1] >= 5


@pytest.mark.asyncio
async def test_device_flow_rejects_access_denied() -> None:
    with pytest.raises(OAuthError, match="denied"):
        await poll_for_device_token(
            _Session({"error": "access_denied"}),
            client_id="public-client-id",
            device_code="opaque-device-code",
            expires_in=60,
            interval=1,
            sleep=_immediate_sleep,
            monotonic=_clock(),
        )


@pytest.mark.asyncio
async def test_device_flow_rejects_non_expiring_oauth_token() -> None:
    with pytest.raises(OAuthError, match="incomplete"):
        await poll_for_device_token(
            _Session({"access_token": "gho_access"}),
            client_id="public-client-id",
            device_code="opaque-device-code",
            expires_in=60,
            interval=1,
            sleep=_immediate_sleep,
            monotonic=_clock(),
        )


async def _immediate_sleep(_: float) -> None:
    return None


def _clock():
    current = 0.0

    def now() -> float:
        nonlocal current
        current += 1
        return current

    return now


@pytest.fixture
def credentials(ha_boundary, monkeypatch):
    module = ha_boundary.load("auth")
    monkeypatch.setattr(module.time, "time", lambda: 10000)
    entry = SimpleNamespace(
        entry_id="entry",
        data={
            CONF_AUTH_METHOD: AUTH_METHOD_OAUTH,
            CONF_ACCESS_TOKEN: "old-access-token",
            CONF_ACCESS_TOKEN_EXPIRES_AT: 10000 + 3600,
            CONF_REFRESH_TOKEN: "old-refresh-token",
        },
    )
    update = Mock(side_effect=lambda entry, *, data: setattr(entry, "data", data))
    hass = SimpleNamespace(
        data={}, config_entries=SimpleNamespace(async_update_entry=update)
    )
    rotated = {
        CONF_AUTH_METHOD: AUTH_METHOD_OAUTH,
        CONF_ACCESS_TOKEN: "new-access-token",
        CONF_ACCESS_TOKEN_EXPIRES_AT: 10000 + 28800,
        CONF_REFRESH_TOKEN: "new-refresh-token",
    }

    async def refresh(*args, **kwargs):
        await asyncio.sleep(0)
        return rotated

    refresh_mock = AsyncMock(side_effect=refresh)
    monkeypatch.setattr(module, "refresh_oauth_token", refresh_mock)
    store = module.CredentialStore(hass, entry)
    return SimpleNamespace(
        store=store,
        entry=entry,
        refresh=refresh_mock,
        update=update,
        module=module,
        rotated=rotated,
    )


@pytest.mark.parametrize("seconds_remaining", [None, -1, 60, 3600, 3660])
async def test_oauth_refreshes_before_sdk_preflight_and_persists_rotated_pair(
    credentials, seconds_remaining
):
    if seconds_remaining is None:
        credentials.entry.data.pop(CONF_ACCESS_TOKEN_EXPIRES_AT)
    else:
        credentials.entry.data[CONF_ACCESS_TOKEN_EXPIRES_AT] = 10000 + seconds_remaining
    tokens = await asyncio.gather(
        *(credentials.store.async_get_access_token() for _ in range(3))
    )
    assert tokens == ["new-access-token"] * 3
    credentials.refresh.assert_awaited_once()
    credentials.update.assert_called_once()
    assert credentials.entry.data[CONF_REFRESH_TOKEN] == "new-refresh-token"
    assert credentials.entry.data[CONF_ACCESS_TOKEN_EXPIRES_AT] == 10000 + 28800


async def test_oauth_with_enough_lifetime_is_not_refreshed(credentials):
    credentials.entry.data[CONF_ACCESS_TOKEN_EXPIRES_AT] = 10000 + 3661
    assert await credentials.store.async_get_access_token() == "old-access-token"
    credentials.refresh.assert_not_awaited()
    credentials.update.assert_not_called()


async def test_enterprise_refresh_reuses_the_entry_host_and_app(credentials):
    credentials.entry.data.update(
        {CONF_GITHUB_HOST: "tenant.ghe.com", CONF_OAUTH_CLIENT_ID: "tenant-client"}
    )
    assert await credentials.store.async_get_access_token() == "new-access-token"
    assert credentials.refresh.call_args.kwargs == {
        "client_id": "tenant-client",
        "refresh_token": "old-refresh-token",
        "host": "tenant.ghe.com",
    }
    assert credentials.entry.data[CONF_GITHUB_HOST] == "tenant.ghe.com"


async def test_pat_is_not_refreshed_or_assigned_an_expiry(credentials):
    credentials.entry.data = {
        CONF_AUTH_METHOD: AUTH_METHOD_PAT,
        CONF_ACCESS_TOKEN: "test-pat",
    }
    assert await credentials.store.async_get_access_token() == "test-pat"
    credentials.refresh.assert_not_awaited()
    assert CONF_ACCESS_TOKEN_EXPIRES_AT not in credentials.entry.data


async def test_refresh_preserves_options_billing_saved_during_request(credentials):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def refresh(*args, **kwargs):
        entered.set()
        await finish.wait()
        return credentials.rotated

    credentials.refresh.side_effect = refresh
    pending = asyncio.create_task(credentials.store.async_get_access_token())
    await entered.wait()
    billing = {"model": "new-model", "multiplier": 0.5}
    credentials.entry.data = {
        **credentials.entry.data,
        CONF_MODEL_BILLING: billing,
        "other_setting": "updated",
    }
    finish.set()
    assert await pending == "new-access-token"
    assert credentials.entry.data[CONF_MODEL_BILLING] == billing
    assert credentials.entry.data["other_setting"] == "updated"


@pytest.mark.parametrize("method", [AUTH_METHOD_PAT, AUTH_METHOD_OAUTH])
@pytest.mark.parametrize("failure", [None, "OAuthError", "ReauthenticationRequired"])
async def test_refresh_discards_stale_response_after_reauthentication(
    credentials, method, failure
):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def refresh(*args, **kwargs):
        entered.set()
        await finish.wait()
        if failure:
            raise getattr(credentials.module, failure)("Old sign-in failed")
        return credentials.rotated

    credentials.refresh.side_effect = refresh
    other_store = credentials.module.CredentialStore(
        credentials.store.hass, credentials.entry
    )
    pending = asyncio.gather(
        credentials.store.async_get_access_token(),
        other_store.async_get_access_token(),
    )
    await entered.wait()
    replacement = {
        CONF_AUTH_METHOD: method,
        CONF_ACCESS_TOKEN: "reauth-access-token",
        CONF_ACCOUNT_ID: "123",
        CONF_MODEL_BILLING: {"model": "keep-model", "multiplier": 0.5},
    }
    if method == AUTH_METHOD_OAUTH:
        replacement.update(
            {
                CONF_ACCESS_TOKEN_EXPIRES_AT: 10000 + 28800,
                CONF_REFRESH_TOKEN: "reauth-refresh-token",
            }
        )
    credentials.entry.data = replacement
    finish.set()
    assert await pending == ["reauth-access-token"] * 2
    assert credentials.entry.data == replacement
    credentials.refresh.assert_awaited_once()
    credentials.update.assert_not_called()


async def test_refresh_rechecks_replaced_refresh_token_even_if_access_is_unchanged(
    credentials,
):
    calls = 0

    async def refresh(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            credentials.entry.data = {
                **credentials.entry.data,
                CONF_REFRESH_TOKEN: "reauth-refresh-token",
            }
            return {**credentials.rotated, CONF_ACCESS_TOKEN: "discard-me"}
        assert kwargs["refresh_token"] == "reauth-refresh-token"
        return credentials.rotated

    credentials.refresh.side_effect = refresh
    assert await credentials.store.async_get_access_token() == "new-access-token"
    assert calls == 2
    credentials.update.assert_called_once()


@pytest.mark.parametrize("payload", [{"id": 123}, {"id": "123"}, {"id": True}, {}, []])
async def test_account_identity_uses_immutable_numeric_github_id(payload):
    from custom_components.github_copilot.auth import async_get_account_id

    response = _Response(payload)
    response.status = 200
    session = SimpleNamespace(get=Mock(return_value=response))
    if payload == {"id": 123}:
        assert await async_get_account_id(session, "test-token") == "123"
    else:
        with pytest.raises(OAuthError, match="invalid account identity"):
            await async_get_account_id(session, "test-token")
    assert session.get.call_args.args == ("https://api.github.com/user",)


@pytest.mark.parametrize("status", [401, 403, 429])
async def test_account_identity_does_not_treat_forbidden_or_rate_limits_as_expiry(
    status,
):
    from aiohttp import ClientResponseError

    from custom_components.github_copilot.auth import ReauthenticationRequired

    response = _Response({})
    response.status = status
    response.raise_for_status = Mock(
        side_effect=ClientResponseError(Mock(), (), status=status)
    )
    session = SimpleNamespace(get=Mock(return_value=response))
    expected = ReauthenticationRequired if status == 401 else OAuthError
    with pytest.raises(expected):
        await async_get_account_id(session, "test-token")
