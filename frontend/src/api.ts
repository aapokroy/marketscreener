export class RunChanged extends Error {
  constructor() {
    super('Прогон сменился в другой вкладке. Загружаем данные нового прогона.')
  }
}

export async function api<T>(
  path: string,
  params: Record<string, string | number> = {},
  body?: unknown,
): Promise<T> {
  const search = new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]))
  const response = await fetch(
    '/api/' + path + '?' + search,
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        },
  )
  if (response.status === 409) throw new RunChanged()
  if (!response.ok) throw new Error('Запрос ' + path + ' завершён с кодом ' + response.status)
  return response.json()
}
