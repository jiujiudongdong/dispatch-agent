"""在仓库根目录运行 python -m scripts.start。"""

import argparse

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="启动本机现场工作台")
    parser.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    uvicorn.run(
        "api.main:app", host="127.0.0.1", port=args.port, proxy_headers=False, access_log=False
    )


if __name__ == "__main__":
    main()
