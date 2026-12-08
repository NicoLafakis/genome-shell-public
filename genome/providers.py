"""Two providers behind one small interface.

History is a list of neutral items:
  {'role': 'user', 'text': str}
  {'role': 'assistant', 'text': str, 'calls': [{'id': str, 'name': str, 'arguments': dict}]}
  {'role': 'tool', 'id': str, 'name': str, 'output': str}
respond(instructions, history, tools, on_text) -> {'text': str, 'calls': [...]}
"""
import http.client
import json
import urllib.error
import urllib.request

from . import openai_signin

NAMESPACE = 'genome'
# OpenAI's sign-in route rejects these request fields (preview limitations, read 2026-11-11). Never send them.
OPENAI_FORBIDDEN = frozenset(('background', 'conversation', 'max_output_tokens', 'max_tool_calls', 'metadata', 'moderation',
                              'multi_agent', 'prompt', 'prompt_cache_retention', 'safety_identifier', 'temperature',
                              'top_logprobs', 'top_p', 'truncation', 'user', 'previous_response_id'))
LIMIT_CODES = {'subscription_sharing_usage_limit_exceeded': 'Your ChatGPT plan allowance for this app is used up for now.',
               'subscription_sharing_usage_unavailable': 'ChatGPT plan usage is not available for this account right now.'}
# With an OpenAI API key the model list holds every kind of model; only these can hold a coding conversation.
CHAT_PREFIXES = ('gpt-', 'o1', 'o3', 'o4', 'chatgpt-')
NOT_CHAT = ('audio', 'realtime', 'tts', 'transcribe', 'image', 'embedding', 'search')


class ProviderError(Exception):
    """A plain sentence for the terminal. `code` is the provider's short code when there is one."""
    def __init__(self, message, code=''):
        super().__init__(message)
        self.code = code


def _http_error(error, who):
    try:
        body = json.loads(error.read().decode('utf-8'))
        detail = body.get('error') if isinstance(body.get('error'), dict) else {}
        code, message = detail.get('code') or detail.get('type') or '', detail.get('message') or ''
    except Exception:
        code, message = '', ''
    text = LIMIT_CODES.get(code) or ('%s refused the request (HTTP %d%s).' % (who, error.code, ': ' + message[:300] if message else ''))
    return ProviderError(text, code or str(error.code))


def _read(response, who):
    """The whole reply body. A connection lost while reading is reported, never retried: the request already arrived."""
    try:
        return response.read().decode('utf-8')
    except (OSError, http.client.HTTPException):
        raise ProviderError('The reply from %s was cut off. Try again.' % who, 'cut_off') from None


def _lines(stream, who):
    try:
        yield from stream
    except (OSError, http.client.HTTPException):
        raise ProviderError('The reply from %s was cut off. Try again.' % who, 'cut_off') from None


def _usage(value):
    """{'input': tokens, 'output': tokens} from either provider's usage block, or None when it was not reported."""
    if not isinstance(value, dict):
        return None
    counts = {'input': value.get('input_tokens'), 'output': value.get('output_tokens')}
    if not all(type(count) is int and count >= 0 for count in counts.values()):
        return None
    return counts


EFFORT_LEVELS = ('default', 'low', 'medium', 'high', 'max')


class OpenAIProvider:
    """Works with either saved OpenAI record: a ChatGPT sign-in, or {'api_key': key} pasted by the owner."""
    name = 'openai'
    resend_after_401 = True          # the scoreboard's copy turns this off, so one counted call is one request

    def __init__(self, store, model=None, *, endpoints=openai_signin.Endpoints(), timeout=600, post=openai_signin._post, effort='default'):
        self.store, self.model, self.endpoints, self.timeout, self._post = store, model, endpoints, timeout, post
        self.effort = effort if effort in EFFORT_LEVELS else 'default'

    def _api_key(self):
        return (self.store.load().get('openai') or {}).get('api_key')

    @property
    def label(self):
        return 'OpenAI (API key)' if self._api_key() else 'OpenAI (ChatGPT sign-in)'

    def _token(self, force=False):
        try:
            return openai_signin.access_token(self.store, endpoints=self.endpoints, post=self._post, force=force)
        except openai_signin.SignInError as error:
            raise ProviderError(str(error), 'sign_in') from None

    def _open(self, request_for, key=None):
        """One retry after a forced refresh when a saved sign-in is refused; an API key is never refreshed.
        A dropped connection is retried by with_retry; once a reply has started it is never resent."""
        key = key or self._api_key()
        for attempt in (0, 1):
            token = key or self._token(force=bool(attempt))
            try:
                return openai_signin.with_retry(lambda: openai_signin.open_url(request_for(token), timeout=self.timeout))
            except urllib.error.HTTPError as error:
                if error.code == 401 and key:
                    error.close()
                    raise ProviderError('OpenAI did not accept that API key.', '401') from None
                if error.code == 401 and not attempt and self.resend_after_401:
                    error.close()
                    continue
                try:
                    raise _http_error(error, 'OpenAI') from None
                finally:
                    error.close()
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                raise ProviderError('Could not reach OpenAI.', 'network') from None

    def models(self, key=None):
        """key checks a pasted API key before it is saved; otherwise the saved record is used."""
        with self._open(lambda token: urllib.request.Request(self.endpoints.resource + '/models',
                                                             headers={'Authorization': 'Bearer ' + token}), key=key) as response:
            listed = json.loads(_read(response, 'OpenAI'))
        entries = [m for m in listed.get('models') or listed.get('data') or [] if isinstance(m, dict)]
        if key or self._api_key():
            entries = sorted((m for m in entries if str(m.get('slug') or m.get('id') or '').startswith(CHAT_PREFIXES)
                              and not any(word in str(m.get('slug') or m.get('id')) for word in NOT_CHAT)),
                             key=lambda m: -(m.get('created') or 0))          # newest first
        return [(m.get('slug') or m.get('id'), m.get('display_name') or m.get('slug') or m.get('id'))
                for m in entries if m.get('visibility', 'list') == 'list' and (m.get('slug') or m.get('id'))]

    @staticmethod
    def _input(history, namespace=True):
        items = []
        for item in history:
            if item['role'] == 'user':
                items.append({'role': 'user', 'content': item['text']})
            elif item['role'] == 'assistant':
                if item.get('text'):
                    items.append({'role': 'assistant', 'content': item['text']})
                for call in item.get('calls') or []:
                    items.append({'type': 'function_call', 'call_id': call['id'], 'name': call['name'],
                                  **({'namespace': NAMESPACE} if namespace else {}), 'arguments': json.dumps(call['arguments'])})
            else:
                items.append({'type': 'function_call_output', 'call_id': item['id'], 'output': item['output']})
        return items

    def body(self, instructions, history, tools):
        """The sign-in route takes tools grouped under a namespace; the plain API key route takes them flat."""
        signed_in = not self._api_key()
        body = {'model': self.model, 'input': self._input(history, signed_in), 'store': False, 'stream': True}
        if instructions:
            body['instructions'] = instructions
        if tools:
            functions = [{'type': 'function', 'name': t['name'], 'description': t['description'], 'parameters': t['parameters']} for t in tools]
            body['tools'] = ([{'type': 'namespace', 'name': NAMESPACE, 'description': 'Tools for working in the current project folder.',
                               'tools': functions}] if signed_in else functions)
        effort = getattr(self, 'effort', 'default')
        if effort in EFFORT_LEVELS and effort != 'default':
            body['reasoning'] = {'effort': 'high' if effort == 'max' else effort}
        assert not OPENAI_FORBIDDEN & set(body)
        return body

    def respond(self, instructions, history, tools=(), on_text=None):
        if not self.model:
            raise ProviderError('No model is selected. Use /model.', 'model')
        raw = json.dumps(self.body(instructions, history, list(tools))).encode('utf-8')
        text, items, finished, usage = [], [], False, None
        with self._open(lambda token: urllib.request.Request(
                self.endpoints.resource + '/responses', data=raw,
                headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json', 'Accept': 'text/event-stream'})) as stream:
            for line in _lines(stream, 'OpenAI'):
                line = line.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                payload = line[5:].strip()
                if not payload or payload == '[DONE]':
                    continue
                try:
                    event = json.loads(payload)
                except ValueError:
                    continue
                kind = event.get('type')
                if kind == 'response.output_text.delta':
                    text.append(event.get('delta') or '')
                    if on_text:
                        on_text(event.get('delta') or '')
                elif kind == 'response.output_item.done' and isinstance(event.get('item'), dict):
                    items.append(event['item'])
                elif kind == 'response.completed':
                    output = (event.get('response') or {}).get('output')
                    if isinstance(output, list) and output:
                        items = output
                    usage = _usage((event.get('response') or {}).get('usage'))
                    finished = True
                elif kind == 'response.failed':
                    error = ((event.get('response') or {}).get('error') or {})
                    code = error.get('code') or ''
                    raise ProviderError(LIMIT_CODES.get(code) or 'OpenAI could not finish the reply (%s).' % (code or 'failed'), code)
                elif kind == 'response.incomplete':
                    raise ProviderError('OpenAI stopped the reply before it was complete.', 'incomplete')
        if not finished:
            raise ProviderError('The reply from OpenAI was cut off before it completed.', 'cut_off')
        calls = []
        for item in items:
            if item.get('type') == 'function_call':
                try:
                    arguments = json.loads(item.get('arguments') or '{}')
                except ValueError:
                    arguments = {'_unreadable_arguments': item.get('arguments')}
                calls.append({'id': item.get('call_id') or item.get('id'), 'name': item.get('name'),
                              'arguments': arguments if isinstance(arguments, dict) else {'value': arguments}})
        return {'text': ''.join(text), 'calls': calls, 'usage': usage}


class AnthropicProvider:
    name = 'anthropic'
    label = 'Claude (API key)'
    base = 'https://api.anthropic.com/v1'
    version = '2023-06-01'

    def __init__(self, store, model=None, *, base=None, timeout=600, max_tokens=8192, effort='default'):
        self.store, self.model, self.timeout, self.max_tokens = store, model, timeout, max_tokens
        self.effort = effort if effort in EFFORT_LEVELS else 'default'
        if base:
            self.base = base

    def _key(self):
        key = (self.store.load().get('anthropic') or {}).get('api_key')
        if not key:
            raise ProviderError('No Claude API key is saved. Run "genome login".', 'sign_in')
        return key

    def _open(self, path, body=None, key=None, accept=None):
        headers = {'x-api-key': key or self._key(), 'anthropic-version': self.version, 'content-type': 'application/json'}
        if accept:
            headers['accept'] = accept
        request = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode('utf-8'), headers=headers)
        try:                             # only the connection is retried; a reply being read is never resent (or billed twice)
            return openai_signin.with_retry(lambda: openai_signin.open_url(request, timeout=self.timeout))
        except urllib.error.HTTPError as error:
            try:
                if error.code == 401:
                    raise ProviderError('Claude did not accept that API key.', '401') from None
                raise _http_error(error, 'Claude') from None
            finally:
                error.close()
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            raise ProviderError('Could not reach Claude.', 'network') from None

    def _call(self, path, body=None, key=None):
        with self._open(path, body, key=key) as response:
            return json.loads(_read(response, 'Claude'))

    def models(self, key=None):
        return [(m['id'], m.get('display_name') or m['id']) for m in self._call('/models?limit=100', key=key).get('data', []) if m.get('id')]

    @staticmethod
    def _messages(history):
        messages = []
        for item in history:
            if item['role'] == 'user':
                messages.append({'role': 'user', 'content': [{'type': 'text', 'text': item['text']}]})
            elif item['role'] == 'assistant':
                blocks = ([{'type': 'text', 'text': item['text']}] if item.get('text') else []) + [
                    {'type': 'tool_use', 'id': c['id'], 'name': c['name'], 'input': c['arguments']} for c in item.get('calls') or []]
                if blocks:
                    messages.append({'role': 'assistant', 'content': blocks})
            else:
                block = {'type': 'tool_result', 'tool_use_id': item['id'], 'content': item['output']}
                if messages and messages[-1]['role'] == 'user' and messages[-1]['content'] and messages[-1]['content'][0]['type'] == 'tool_result':
                    messages[-1]['content'].append(block)          # all results for one assistant turn go back together
                else:
                    messages.append({'role': 'user', 'content': [block]})
        return messages

    @staticmethod
    def _parse_json_reply(reply, on_text=None):
        content = reply.get('content') if isinstance(reply, dict) else None
        blocks = content if isinstance(content, list) else []
        text = ''.join(b.get('text', '') for b in blocks if isinstance(b, dict) and b.get('type') == 'text')
        if text and on_text:
            on_text(text)
        calls = []
        for b in blocks:
            if isinstance(b, dict) and b.get('type') == 'tool_use':
                raw_input = b.get('input')
                arguments = raw_input if isinstance(raw_input, dict) else ({'value': raw_input} if raw_input is not None else {})
                calls.append({'id': b.get('id') or '', 'name': b.get('name') or '', 'arguments': arguments})
        if isinstance(reply, dict) and reply.get('stop_reason') == 'max_tokens' and not calls:
            raise ProviderError('Claude ran out of room before finishing the reply.', 'max_tokens')
        return {'text': text, 'calls': calls, 'usage': _usage(reply.get('usage') if isinstance(reply, dict) else None)}

    @staticmethod
    def _parse_sse_stream(lines, on_text=None):
        text, blocks, calls = [], {}, []
        stop_reason, finished = None, False
        input_tokens, output_tokens = None, None
        for raw_line in lines:
            line = (raw_line.decode('utf-8', 'replace') if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)).strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if not payload or payload == '[DONE]':
                continue
            try:
                event = json.loads(payload)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get('type')
            if kind == 'message_start':
                usage = (event.get('message') or {}).get('usage') if isinstance(event.get('message'), dict) else None
                if isinstance(usage, dict):
                    if type(usage.get('input_tokens')) is int and usage['input_tokens'] >= 0:
                        input_tokens = usage['input_tokens']
                    if type(usage.get('output_tokens')) is int and usage['output_tokens'] >= 0:
                        output_tokens = usage['output_tokens']
            elif kind == 'content_block_start':
                idx = event.get('index')
                block = event.get('content_block')
                if isinstance(block, dict):
                    btype = block.get('type')
                    if btype == 'text':
                        blocks[idx] = {'type': 'text'}
                        initial = block.get('text')
                        if isinstance(initial, str) and initial:
                            text.append(initial)
                            if on_text:
                                on_text(initial)
                    elif btype == 'tool_use':
                        blocks[idx] = {'type': 'tool_use', 'id': block.get('id') or '', 'name': block.get('name') or '',
                                       'initial_input': block.get('input'), 'json_parts': []}
            elif kind == 'content_block_delta':
                idx = event.get('index')
                delta = event.get('delta')
                if isinstance(delta, dict):
                    dtype = delta.get('type')
                    if dtype == 'text_delta':
                        piece = delta.get('text') or ''
                        if piece:
                            text.append(piece)
                            if on_text:
                                on_text(piece)
                    elif dtype == 'input_json_delta':
                        piece = delta.get('partial_json')
                        if isinstance(piece, str) and idx in blocks and blocks[idx].get('type') == 'tool_use':
                            blocks[idx]['json_parts'].append(piece)
            elif kind == 'content_block_stop':
                idx = event.get('index')
                blk = blocks.pop(idx, None)
                if blk and blk.get('type') == 'tool_use':
                    raw_json = ''.join(blk['json_parts']).strip()
                    if raw_json:
                        try:
                            parsed = json.loads(raw_json)
                        except ValueError:
                            parsed = {'_unreadable_arguments': raw_json}
                        arguments = parsed if isinstance(parsed, dict) else {'value': parsed}
                    else:
                        init = blk.get('initial_input')
                        arguments = init if isinstance(init, dict) else {}
                    calls.append({'id': blk['id'], 'name': blk['name'], 'arguments': arguments})
            elif kind == 'message_delta':
                delta = event.get('delta')
                if isinstance(delta, dict) and delta.get('stop_reason') is not None:
                    stop_reason = delta.get('stop_reason')
                usage = event.get('usage')
                if isinstance(usage, dict):
                    if type(usage.get('input_tokens')) is int and usage['input_tokens'] >= 0:
                        input_tokens = usage['input_tokens']
                    if type(usage.get('output_tokens')) is int and usage['output_tokens'] >= 0:
                        output_tokens = usage['output_tokens']
            elif kind == 'message_stop':
                finished = True
            elif kind == 'error':
                err = event.get('error') if isinstance(event.get('error'), dict) else {}
                code = err.get('type') or err.get('code') or 'error'
                msg = err.get('message') or ''
                raise ProviderError('Claude could not finish the reply (%s%s).' % (code, ': ' + msg[:300] if msg else ''), code)
        if not finished:
            raise ProviderError('The reply from Claude was cut off before it completed.', 'cut_off')
        if stop_reason == 'max_tokens' and not calls:
            raise ProviderError('Claude ran out of room before finishing the reply.', 'max_tokens')
        usage = _usage({'input_tokens': input_tokens, 'output_tokens': output_tokens}) if (
            input_tokens is not None and output_tokens is not None) else None
        return {'text': ''.join(text), 'calls': calls, 'usage': usage}

    def build_body(self, instructions, history, tools=()):
        body = {'model': self.model, 'max_tokens': self.max_tokens, 'messages': self._messages(history), 'stream': True}
        if instructions:
            body['system'] = instructions
        if tools:
            body['tools'] = [{'name': t['name'], 'description': t['description'], 'input_schema': t['parameters']} for t in tools]
        effort = getattr(self, 'effort', 'default')
        if effort in EFFORT_LEVELS and effort != 'default':
            body['output_config'] = {'effort': effort}
        return body

    def respond(self, instructions, history, tools=(), on_text=None):
        if not self.model:
            raise ProviderError('No model is selected. Use /model.', 'model')
        body = self.build_body(instructions, history, tools)
        with self._open('/messages', body, accept='text/event-stream') as response:
            ctype = (response.headers.get('Content-Type') or '').lower() if getattr(response, 'headers', None) else ''
            if 'text/event-stream' in ctype:
                return self._parse_sse_stream(_lines(response, 'Claude'), on_text)
            if 'application/json' in ctype:
                return self._parse_json_reply(json.loads(_read(response, 'Claude')), on_text)
            stream = iter(_lines(response, 'Claude'))
            try:
                first = next(stream)
            except StopIteration:
                raise ProviderError('The reply from Claude was cut off before it completed.', 'cut_off') from None
            first_text = first.decode('utf-8', 'replace') if isinstance(first, (bytes, bytearray)) else str(first)
            if first_text.lstrip().startswith('{'):
                rest = [chunk.decode('utf-8', 'replace') if isinstance(chunk, (bytes, bytearray)) else str(chunk) for chunk in stream]
                return self._parse_json_reply(json.loads(first_text + ''.join(rest)), on_text)
            def _chained():
                yield first
                yield from stream
            return self._parse_sse_stream(_chained(), on_text)


PROVIDERS = {'openai': OpenAIProvider, 'anthropic': AnthropicProvider}
