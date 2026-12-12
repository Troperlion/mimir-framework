"""Emit REST editor helpers from the live Lua registry without writing files."""

import json
from pathlib import Path
from urllib.parse import quote


GLOBALS = ("log", "read_json", "write_json")


def _functions(api):
    def walk(value, path):
        if not isinstance(value, dict):
            return
        if value.get("native_function") is True:
            if path:
                yield path
            return
        for key in sorted(value):
            yield from walk(value[key], path + (str(key),))

    return sorted(set(walk(api, ())) | {(name,) for name in GLOBALS})


def _metadata(path, signatures, annotations):
    native = ".".join(path)
    qualified = native if len(path) == 1 and native in GLOBALS else "Mimir." + native
    keys = (qualified, native)
    signature = next((str(signatures[key]) for key in keys if key in signatures), "...")
    annotation = next((annotations[key] for key in keys if key in annotations), {})
    arguments = []
    for position, parameter in enumerate(signature.split(","), 1):
        parameter = parameter.strip()
        if not parameter:
            continue
        name = parameter.rstrip("?")
        value = annotation.get(name) if isinstance(annotation, dict) else None
        kind, optional = "any", parameter.endswith("?") or name == "..."
        if isinstance(value, (tuple, list)) and len(value) == 2:
            kind, optional = str(value[0]), bool(value[1])
        elif isinstance(value, dict):
            kind, optional = str(value.get("type", "any")), bool(value.get("optional", optional))
        elif value is not None:
            kind = str(value)
        arguments.append({"position": position, "name": name, "type": kind,
                          "optional": optional, "variadic": name == "..."})
    return native, qualified + "(" + signature + ")", arguments


def _schema(name):
    return {"$ref": "#/components/schemas/" + name}


def _body(schema, example=None):
    content = {"schema": schema}
    if example is not None:
        content["example"] = example
    return {"required": True, "content": {"application/json": content}}


def _responses(schema, description):
    result = {"200": {"description": description,
                      "content": {"application/json": {"schema": schema}}}}
    for status in ("400", "401", "408", "413", "500", "503"):
        result[status] = {"$ref": "#/components/responses/HTTP" + status}
    return result


def _tag(properties, required, description):
    return {"type": "object", "description": description,
            "required": ["$mimir_session", *required],
            "properties": {"$mimir_session": _schema("SessionId"), **properties}}


def _schemas():
    value = _schema("WireValue")
    args = {"type": "array", "items": value,
            "description": "Lua positional arguments. Omit trailing defaults; use null to skip an optional position.",
            "default": []}
    return {
        "SessionId": {"type": "string", "description": "The session returned by GET /api. Tags and function handles cannot be reused after a server restart."},
        "WireValue": {
            "description": "A native Lua value. JSON null maps to nil, and false remains false. Ordinary strings are UTF-8. Arrays map to contiguous Lua keys 1..N; JSON objects map to string-keyed tables. Lua has one table type, so an empty table is exported as []. Session-scoped tags preserve integers outside JavaScript's exact range, non-finite numbers, negative zero, arbitrary string bytes, mixed/sparse keys and native functions. These tags must contain the current GET /api session identifier.",
            "anyOf": [{"type": "null"}, {"type": "boolean"}, {"type": "number"}, {"type": "string"},
                      {"type": "array", "items": value}, {"type": "object", "additionalProperties": value},
                      _schema("IntegerValue"), _schema("FloatValue"), _schema("BytesValue"),
                      _schema("TableValue"), _schema("FunctionReference"), _schema("FloatArray")],
        },
        "IntegerValue": _tag({"$mimir_integer": {"type": "string", "pattern": "^-?(0|[1-9][0-9]*)$"}},
                             ["$mimir_integer"], "Exact signed 64-bit Lua integer as decimal text. Valid range: -9223372036854775808 through 9223372036854775807."),
        "FloatValue": _tag({"$mimir_float": {"type": "string", "enum": ["nan", "inf", "-inf", "-0"]}},
                           ["$mimir_float"], "A non-finite Lua floating point number or IEEE negative zero (-0)."),
        "BytesValue": _tag({"$mimir_bytes": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 255}}},
                           ["$mimir_bytes"], "A Lua string containing arbitrary bytes, including NUL and invalid UTF-8. A valid UTF-8 result may instead be returned as an ordinary JSON string."),
        "TableValue": _tag({"$mimir_table": {"type": "array", "items": {"type": "array", "prefixItems": [value, value], "minItems": 2, "maxItems": 2}}},
                           ["$mimir_table"], "A sparse or mixed-key Lua table represented by key/value pairs. Keys preserve their Lua types; nil and NaN keys are invalid. Pair order is unspecified."),
        "FunctionReference": _tag({"$mimir_function": {"type": "integer"}}, ["$mimir_function"],
                                  "A native function returned by discovery or another API call. It can be invoked via POST /call with its integer handle or passed back as an argument to a native function."),
        "FloatArray": _tag({"$mimir_array_kind": {"const": "float"}, "data": {"type": "array", "items": {"anyOf": [{"type": "number"}, _schema("FloatValue")]}}},
                           ["$mimir_array_kind", "data"], "An explicit floating point Lua array. Integral-valued elements retain math.type(value) == 'float'."),
        "Arguments": args,
        "CallRequest": {
            "type": "object", "properties": {"path": {"type": "string", "minLength": 1,
                "description": "Native dotted path, such as Model.forward or Mimir.Model.forward."},
                "function": {"type": "integer", "description": "A current-session $mimir_function handle."},
                "args": _schema("Arguments")},
            "oneOf": [{"required": ["path"], "not": {"required": ["function"]}},
                      {"required": ["function"], "not": {"required": ["path"]}}],
        },
        "NamedCallRequest": {"type": "object", "properties": {"args": _schema("Arguments")},
                             "description": "The URL selects the native function. Native configuration tables remain extensible; argument type metadata is documentation rather than a second validation layer."},
        "Results": {"type": "object", "required": ["results"], "properties": {"results": {"type": "array", "items": value}},
                    "description": "Every native Lua return slot in order. Positional nil values are JSON null, including trailing nil; false is never converted to an exception or omitted."},
        "Error": {"type": "object", "required": ["error"], "properties": {"error": {"type": "string"}}},
        "Reply": {"oneOf": [_schema("Results"), _schema("Error")],
                  "description": "Native Lua exceptions use {error:string}. Lua APIs returning false/error or nil/error remain raw {results:[...]}; inspect all result slots. Native failures still use HTTP 200, while HTTP/protocol failures use 4xx/5xx."},
        "Discovery": {"type": "object", "required": ["globals", "session"],
                      "properties": {"globals": {"type": "object", "additionalProperties": value}, "session": _schema("SessionId")}},
        "Health": {"type": "object", "required": ["status", "service", "host", "port"],
                   "properties": {"status": {"const": "ok"}, "service": {"const": "mimir"},
                                  "host": {"type": "string"}, "port": {"type": "integer"}}},
        "Shutdown": {"type": "object", "required": ["status"], "properties": {"status": {"const": "stopping"}}},
    }


def generate(root, api, signatures, annotations):
    """Return deterministic OpenAPI and HTTP request files for the exact registry."""
    root = Path(root)
    functions = _functions(api)
    errors = {"400": "Malformed HTTP or native call request.", "401": "Bearer token is missing or invalid.",
              "408": "HTTP request timeout.", "413": "Configured request size limit exceeded.",
              "500": "Internal REST error.", "503": "Server is stopping."}
    responses = {"HTTP" + status: {"description": description,
                 "content": {"application/json": {"schema": _schema("Error")}}}
                 for status, description in errors.items()}
    responses["HTTP401"]["headers"] = {"WWW-Authenticate": {"schema": {"type": "string"}, "description": "Bearer authentication challenge."}}
    health = _responses(_schema("Health"), "Server is available. This endpoint does not require authentication.")
    del health["401"]
    paths = {
        "/health": {"get": {"operationId": "health", "summary": "Check the local REST service", "security": [], "responses": health}},
        "/api": {"get": {"operationId": "discover", "summary": "Discover live native namespaces, handles and session", "responses": _responses(_schema("Discovery"), "Live Lua API and current session.")}},
        "/call": {"post": {"operationId": "call", "summary": "Invoke a native path or returned function handle",
                   "requestBody": _body(_schema("CallRequest"), {"path": "Model.total_params", "args": []}),
                   "responses": _responses(_schema("Reply"), "Raw native Lua return tuple or native exception.")}},
        "/shutdown": {"post": {"operationId": "shutdown", "summary": "Stop the local REST service",
                       "requestBody": _body({"type": "object"}, {}),
                       "responses": _responses(_schema("Shutdown"), "Shutdown requested.")}},
    }
    http = ["# Generated by scripts/python/tools/generate_ide_helpers.py from the live Lua registry.",
            "# IDE reference: ../README.md", "# Fill positional args according to each signature; [] is only a placeholder.",
            "# Omit trailing defaults or use null to skip an optional position.",
            "# Results preserve every Lua nil/false slot. Inspect results as well as error.",
            "# Fetch /api first for the session required by lossless value tags and native handles.",
            "@baseUrl = http://127.0.0.1:8765", "@token = replace-with-rest-token", "",
            "### Health (no authentication)", "GET {{baseUrl}}/health", "",
            "### Discover live API and current session", "GET {{baseUrl}}/api", "Authorization: Bearer {{token}}", "",
            "### Generic path or returned function handle", "POST {{baseUrl}}/call", "Authorization: Bearer {{token}}",
            "Content-Type: application/json", "", '{"path":"Model.total_params","args":[]}', ""]
    for path in functions:
        native, signature, arguments = _metadata(path, signatures, annotations)
        endpoint = "/call/" + "/".join(quote(segment, safe="_") for segment in path)
        paths[endpoint] = {"post": {"operationId": "call." + native, "summary": signature,
            "x-lua-path": native, "x-lua-signature": signature, "x-lua-arguments": arguments,
            "requestBody": _body(_schema("NamedCallRequest"), {"args": []}),
            "responses": _responses(_schema("Reply"), "Raw native Lua return tuple or native exception.")}}
        http.append("### " + signature)
        for argument in arguments:
            mode = "variadic" if argument["variadic"] else "optional" if argument["optional"] else "required"
            http.append("# " + str(argument["position"]) + ". " + argument["name"] + ": " + argument["type"] + " (" + mode + ")")
        http += ["POST {{baseUrl}}" + endpoint, "Authorization: Bearer {{token}}", "Content-Type: application/json", "", '{"args":[]}', ""]
    http += ["### Stop the local REST service", "POST {{baseUrl}}/shutdown", "Authorization: Bearer {{token}}",
             "Content-Type: application/json", "", "{}", ""]
    specification = {"openapi": "3.1.0", "info": {"title": "Mímir native Lua REST API", "version": "1.0.0",
        "description": "Generated from the registered Lua reference API. Calls execute synchronously against the native Mímir model/context. Configurations remain extensible. HTTP status and raw Lua results are separate contracts."},
        "servers": [{"url": "/"}], "externalDocs": {"description": "Framework IDE documentation", "url": "../README.md"},
        "security": [{"bearerAuth": []}], "paths": paths,
        "components": {"securitySchemes": {"bearerAuth": {"type": "http", "scheme": "bearer"}},
                       "schemas": _schemas(), "responses": responses}}
    return {root / "ide/rest/openapi.json": json.dumps(specification, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            root / "ide/rest/mimir.http": "\n".join(http)}
