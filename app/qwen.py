from __future__ import annotations

import json
import logging
from typing import AsyncIterator

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class QwenError(Exception):
    """Ошибка при обращении к llama.cpp."""


class QwenClient:
    def __init__(self) -> None:
        self.base_url = settings.qwen_base_url.rstrip("/")
        self.timeout = httpx.Timeout(settings.qwen_timeout)
        self._client: httpx.AsyncClient | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if settings.qwen_api_key:
            headers["Authorization"] = (
                f"Bearer {settings.qwen_api_key.get_secret_value()}"
            )
        return headers

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                headers=self._headers(),
                limits=httpx.Limits(
                    max_keepalive_connections=16,
                    max_connections=32,
                    keepalive_expiry=60.0,
                ),
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def health(self) -> dict:
        try:
            client = await self._get_client()
            response = await client.get(f"{self.base_url}/health")
            return {
                "reachable": True,
                "status_code": response.status_code,
                "healthy": response.is_success,
            }
        except httpx.RequestError:
            return {"reachable": False, "healthy": False}


    def _build_messages(
        self, message: str, system_prompt: str | None, context: str | None, 
        history: list[dict] | None = None, summary: str | None = None
    ) -> list[dict]:
        final_system = (system_prompt or "").strip()
        

        if summary:
            final_system += f"\n\n[Резюме предыдущего диалога: {summary}]"
        if context and context.strip():
            rag_instructions = (
                "Ты — экспертный ИИ-ассистент. Отвечай максимально подробно только о том что написанно в фрагментах, если там нет информации то так и напиши.\n"
                "Если вопрос касается настройки, распиши пошаговый алгоритм действий, объясни, для чего нужна каждая команда.\n"
                "Используй Markdown для оформления команд (блоки кода ```).\n\n"
                "Фрагменты документов:\n\n"
            )
            final_system = (
                (final_system + "\n\n" if final_system else "")
                + rag_instructions
                + context
            )

        messages: list[dict] = []
        if final_system:
            messages.append({"role": "system", "content": final_system})

        if history:
            for m in history:
                role = m.get("role")
                content = m.get("content")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": message + " /no_think"})
        return messages

    def _payload(self, messages: list[dict], stream: bool) -> dict:
        payload = {
            "messages": messages,
            "max_tokens": settings.qwen_max_tokens,
            "temperature": settings.qwen_temperature,
            "stream": stream,
            "cache_prompt": False,  
        }
        if settings.qwen_model:
            payload["model"] = settings.qwen_model
        return payload


    async def chat(
        self,
        message: str,
        system_prompt: str | None = None,
        context: str | None = None,
        history: list[dict] | None = None,
        summary: str | None = None,
    ) -> str:
        messages = self._build_messages(message, system_prompt, context, history, summary)
        payload = self._payload(messages, stream=False)

        try:
            client = await self._get_client()
            response = await client.post(
                f"{self.base_url}/v1/chat/completions", json=payload
            )
            response.raise_for_status()
            data = response.json()

            choice = data["choices"][0]
            answer = choice["message"]["content"]
            finish = choice.get("finish_reason")
            if finish == "length":
                logger.warning(
                    "Qwen обрезал ответ по max_tokens. usage=%s",
                    data.get("usage"),
                )

            if not isinstance(answer, str) or not answer.strip():
                raise QwenError("Модель вернула пустой ответ.")
            return answer.strip()

        except httpx.TimeoutException as exc:
            raise QwenError("Истекло время ожидания ответа Qwen.") from exc
        except httpx.HTTPStatusError as exc:
            raise QwenError(
                f"llama.cpp вернул HTTP {exc.response.status_code}."
            ) from exc
        except httpx.RequestError as exc:
            raise QwenError(
                "Не удалось подключиться к llama.cpp server."
            ) from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise QwenError(
                "Не удалось разобрать ответ llama.cpp."
            ) from exc
    async def summarize_history(self, text_to_summarize: str) -> str:
        prompt = (
            "Ниже приведен фрагмент диалога пользователя и ассистента.\n"
            "Твоя задача — написать подробное резюме этого диалога.\n"
            "ОБЯЗАТЕЛЬНО сохрани: имена, цифры, названия документов, "
            "технические детали и суть вопросов пользователя. "
            "Резюме будет использоваться, чтобы продолжить диалог, поэтому не упускай важные факты.\n\n"
            f"Диалог:\n{text_to_summarize}"
        )
        messages = [{"role": "user", "content": prompt}]
        payload = self._payload(messages, stream=False)
        
        client = await self._get_client()
        response = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    
    async def rewrite_query(self, message: str, history: list[dict] | None = None) -> str:
        recent_history = history[-2:] if history else []
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in recent_history])

        prompt = (
            "You are a search query translator. Translate the user's question into ENGLISH "
            "and make it a standalone search query. Keep technical terms exact.\n"
            "DO NOT answer the question. Reply ONLY with the translation.\n\n"
            f"History:\n{history_text}\n\n"
            f"User question: {message}\n\n"
            "English search query: /no_think" 
        )
        messages = [{"role": "user", "content": prompt}]
        
        payload = {"messages": messages, "max_tokens": 100, "temperature": 0.0, "cache_prompt": False}
        
        try:
            client = await self._get_client()
            resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            
            rewritten = data["choices"][0]["message"]["content"].strip()
            rewritten = rewritten.replace('"', '').replace("'", "")
            
            if not rewritten:
                logger.warning("rewrite_query вернул пустоту. Используем оригинал.")
                return message
                
            logger.info(f"Переформулировка: '{message}' -> '{rewritten}'")
            return rewritten
        except Exception as e:
            logger.error(f"Ошибка rewrite_query: {e}")
            return message
    async def chat_stream(
        self,
        message: str,
        system_prompt: str | None = None,
        context: str | None = None,
        history: list[dict] | None = None,
        summary: str | None = None, 
    ) -> AsyncIterator[dict]:
        messages = self._build_messages(message, system_prompt, context, history, summary)
        payload = self._payload(messages, stream=True)

        try:
            client = await self._get_client()
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise QwenError(f"llama.cpp вернул HTTP {response.status_code}: {body[:200]!r}")

                async for line in response.aiter_lines():
                    if not line.startswith("data: "): continue
                    chunk_str = line[6:].strip()
                    if not chunk_str or chunk_str == "[DONE]": break
                    try: chunk = json.loads(chunk_str)
                    except json.JSONDecodeError: continue
                    
                    choice = (chunk.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content")
                    
                    if content or reasoning:
                        yield {"content": content or "", "reasoning": reasoning or ""}

                    if choice.get("finish_reason") == "length":
                        logger.warning("Стрим Qwen завершён по max_tokens")

        except httpx.TimeoutException as exc:
            raise QwenError("Истекло время ожидания ответа Qwen.") from exc
        except httpx.RequestError as exc:
            raise QwenError("Не удалось подключиться к llama.cpp server.") from exc
qwen_client = QwenClient()