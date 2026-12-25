"""Run one local API worker."""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("filing_analyst.api.main:app", host="127.0.0.1", port=8000,
                workers=1, proxy_headers=False)
