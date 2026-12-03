# -*- coding: utf-8 -*-
import logging
import os
from tablestore import OTSClient

from auth_security import (
    authenticate_request,
    build_json_response,
    parse_event_payload,
)

# --- 配置区 ---
OTS_ENDPOINT = os.environ.get("OTS_ENDPOINT", "https://srt.cn-hangzhou.ots.aliyuncs.com")
OTS_INSTANCE = os.environ.get("OTS_INSTANCE", "srt")
MAIN_TABLE = os.environ.get("OTS_MAIN_TABLE", "user_profiles")


def handler(event, context):
    logger = logging.getLogger()
    try:
        payload = parse_event_payload(event)
        authenticated_username = authenticate_request(payload)

        q_params = payload.get("queryParameters") or payload.get("queryStringParameters") or {}
        p_params = payload.get("pathParameters") or {}
        requested_username = q_params.get("username") or p_params.get("username")
        if requested_username and str(requested_username) != authenticated_username:
            return build_json_response(403, {"error": "Forbidden"})

        creds = context.credentials
        if not creds:
            return build_json_response(500, {"error": "Internal Server Error"})

        client = OTSClient(
            OTS_ENDPOINT,
            creds.access_key_id,
            creds.access_key_secret,
            OTS_INSTANCE,
            sts_token=creds.security_token,
        )

        primary_key = [("username", authenticated_username)]
        columns_to_get = ["nickname", "description", "avatar_url"]
        _, row, _ = client.get_row(MAIN_TABLE, primary_key, columns_to_get)

        if row:
            attrs = {col[0]: col[1] for col in row.attribute_columns}
            return build_json_response(
                200,
                {
                    "status": "success",
                    "profile": {
                        "nickname": attrs.get("nickname", authenticated_username),
                        "description": attrs.get("description", ""),
                        "avatarUrl": attrs.get("avatar_url", ""),
                    },
                },
            )
        return build_json_response(404, {"error": "User not found"})

    except PermissionError:
        return build_json_response(401, {"error": "Unauthorized"})
    except ValueError as exc:
        return build_json_response(400, {"error": str(exc)})
    except Exception:
        logger.exception("Get profile handler failed")
        return build_json_response(500, {"error": "Internal Server Error"})
