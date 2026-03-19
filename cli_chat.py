import asyncio

from service.chat_service_cli import ChatService


async def main():
    chat_service = ChatService()
    session_id = "cli_session"

    print("================================")
    print("Qwen LLM Service 已启动")
    print("输入 quit 退出")
    print("================================")

    while True:
        user_input = input("\n你: ").strip()

        if user_input.lower() in ["quit", "exit", "退出"]:
            break

        print("Qwen:", end=" ", flush=True)
        await chat_service.stream_chat_async(session_id, user_input)


if __name__ == "__main__":
    asyncio.run(main())