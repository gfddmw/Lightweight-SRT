# -*- coding: utf-8 -*-
import logging
import os
from tablestore import Direction, INF_MAX, INF_MIN, OTSClient, Row

from auth_security import (
    build_json_response,
    hash_password,
    issue_jwt,
    parse_event_payload,
    parse_json_body,
    verify_password,
)

# --- 配置区 ---
OTS_ENDPOINT = os.environ.get("OTS_ENDPOINT", "https://srt.cn-hangzhou.ots.aliyuncs.com")
OTS_INSTANCE = os.environ.get("OTS_INSTANCE", "srt")
MAIN_TABLE = os.environ.get("OTS_MAIN_TABLE", "user_profiles")
INDEX_NAME = os.environ.get("OTS_EMAIL_INDEX", "email")


def handler(event, context):
    logger = logging.getLogger()
    try:
        payload = parse_event_payload(event)
        params = parse_json_body(payload)

        username_input = str(params.get("username") or "").strip()
        password_input = str(params.get("password") or "")

        if not username_input or not password_input:
            return build_json_response(400, {"error": "用户名或密码不能为空"})

        creds = context.credentials
        client = OTSClient(
            OTS_ENDPOINT,
            creds.access_key_id,
            creds.access_key_secret,
            OTS_INSTANCE,
            sts_token=creds.security_token,
        )

        target_row = None

        if "@" in username_input:
            normalized_email = username_input.lower()
            inclusive_start_pk = [("email", normalized_email), ("username", INF_MIN)]
            exclusive_end_pk = [("email", normalized_email), ("username", INF_MAX)]
            _, _, row_list, _ = client.get_range(
                INDEX_NAME,
                Direction.FORWARD,
                inclusive_start_pk,
                exclusive_end_pk,
                columns_to_get=["password"],
                limit=1,
            )
            if row_list:
                target_row = row_list[0]
        else:
            primary_key = [("username", username_input)]
            _, target_row, _ = client.get_row(MAIN_TABLE, primary_key, columns_to_get=["password", "email"])

        if not target_row:
            return build_json_response(401, {"error": "用户名或密码错误"})

        attrs = {col[0]: col[1] for col in target_row.attribute_columns}
        db_pwd = attrs.get("password")
        valid, needs_rehash = verify_password(password_input, str(db_pwd or ""))
        if not valid:
            return build_json_response(401, {"error": "用户名或密码错误"})

        pk_map = {pk[0]: pk[1] for pk in target_row.primary_key}
        res_username = str(pk_map.get("username") or ("" if "@" in username_input else username_input))
        res_email = str(pk_map.get("email") or attrs.get("email") or (username_input.lower() if "@" in username_input else ""))

        if needs_rehash and res_username:
            try:
                new_hash = hash_password(password_input)
                client.update_row(
                    MAIN_TABLE,
                    Row([("username", res_username)], {"PUT": [("password", new_hash)]}),
                    None,
                )
            except Exception:
                logger.warning("Failed to upgrade password hash for user")

        auth_data = {
            "user": {
                "id": 0,
                "username": res_username,
                "email": res_email,
                "password": "",
            },
            "access_token": issue_jwt(res_username, token_type="access"),
            "refresh_token": issue_jwt(res_username, token_type="refresh"),
        }
        return build_json_response(200, auth_data)

    except ValueError as exc:
        return build_json_response(400, {"error": str(exc)})
    except Exception:
        logger.exception("Login handler failed")
        return build_json_response(500, {"error": "Internal Server Error"})
