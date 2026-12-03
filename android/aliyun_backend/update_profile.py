# -*- coding: utf-8 -*-
import logging
import os
from tablestore import Condition, OTSClient, OTSClientError, Row, RowExistenceExpectation

from auth_security import (
    authenticate_request,
    build_json_response,
    parse_event_payload,
    parse_json_body,
    validate_avatar_url,
)

# --- 配置区 ---
OTS_ENDPOINT = os.environ.get("OTS_ENDPOINT", "https://srt.cn-hangzhou.ots.aliyuncs.com")
OTS_INSTANCE = os.environ.get("OTS_INSTANCE", "srt")
MAIN_TABLE = os.environ.get("OTS_MAIN_TABLE", "user_profiles")

MAX_NICKNAME_LEN = 32
MAX_DESCRIPTION_LEN = 200


def handler(event, context):
    logger = logging.getLogger()
    try:
        payload = parse_event_payload(event)
        authenticated_username = authenticate_request(payload)
        params = parse_json_body(payload)

        q_params = payload.get("queryParameters") or payload.get("queryStringParameters") or {}
        requested_username = params.get("username") or q_params.get("username")
        if requested_username and str(requested_username) != authenticated_username:
            return build_json_response(403, {"error": "Forbidden"})

        nickname = params.get("nickname")
        description = params.get("description")
        avatar_url = params.get("avatarUrl") or params.get("avatar_url")

        attributes = []
        if nickname is not None:
            cleaned_nickname = str(nickname).strip()
            if not cleaned_nickname or len(cleaned_nickname) > MAX_NICKNAME_LEN:
                return build_json_response(400, {"error": "昵称长度需在 1 到 32 个字符之间"})
            attributes.append(("nickname", cleaned_nickname))
        if description is not None:
            cleaned_description = str(description).strip()
            if len(cleaned_description) > MAX_DESCRIPTION_LEN:
                return build_json_response(400, {"error": "个人简介长度不能超过 200 个字符"})
            attributes.append(("description", cleaned_description))
        if avatar_url is not None and avatar_url != "":
            attributes.append(("avatar_url", validate_avatar_url(avatar_url)))

        if not attributes:
            return build_json_response(200, {"status": "success", "message": "nothing to update"})

        creds = context.credentials
        client = OTSClient(
            OTS_ENDPOINT,
            creds.access_key_id,
            creds.access_key_secret,
            OTS_INSTANCE,
            sts_token=creds.security_token,
        )

        primary_key = [("username", authenticated_username)]
        client.update_row(
            MAIN_TABLE,
            Row(primary_key, {"PUT": attributes}),
            Condition(RowExistenceExpectation.EXPECT_EXIST),
        )
        return build_json_response(200, {"status": "success", "message": "Profile updated"})

    except PermissionError:
        return build_json_response(401, {"error": "Unauthorized"})
    except ValueError as exc:
        return build_json_response(400, {"error": str(exc)})
    except OTSClientError as exc:
        if "Condition check failed" in str(exc):
            return build_json_response(404, {"error": "User not found"})
        logger.exception("Tablestore update failed")
        return build_json_response(500, {"error": "Internal Server Error"})
    except Exception:
        logger.exception("Update profile handler failed")
        return build_json_response(500, {"error": "Internal Server Error"})
