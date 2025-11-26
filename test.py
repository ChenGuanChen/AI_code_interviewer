import asyncio, pyvts

plugin_info = {
    "plugin_name": "test_control",
    "developer": "you",
    "authentication_token_path": "./vts_token.txt"
}

async def main():
    vts = pyvts.vts(plugin_info=plugin_info)
    await vts.connect()
    await vts.request_authenticate_token()
    await vts.request_authenticate()

    # 列出 hotkeys
    res = await vts.request(vts.vts_request.requestHotKeyList())
    for hk in res["data"]["availableHotkeys"]:
        print(hk["name"])

    input("OK?")

    while(1):
    # 觸發某個 hotkey（換成你的名稱）
        instr = input("action?")
        req = vts.vts_request.requestTriggerHotKey(instr)
        await vts.request(req)

asyncio.run(main())
