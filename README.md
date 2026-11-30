# Robot Outpost · соревнование по RL

Роботы защищают аванпост от пришельцев. Цель агента — продержаться как можно дольше на поле 5 × 5.

## Изменения

### Rainbow DQN

Внедрена и адаптирована реализация Rainbow DQN из [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/rainbow_atari.py)

### FrameStack

Добавлен и адаптирован класс FrameStack из [OpenAI Baselines](https://github.com/openai/baselines/blob/7c520852d9cf4eaaad326a3d548efc915dc60c10/baselines/common/atari_wrappers.py). Для формирования наблюдения объединяются четыре последовательных RGB-кадра.

### Частота обновления целевой сети

Изменена с 1000 до 3000 (`TARGET_NETWORK_FREQUENCY`) шагов среды.

```python
if steps % TARGET_NETWORK_FREQUENCY == 0:
                target_network.load_state_dict(q_network.state_dict())
```

### Адаптированы train, validation

Базовые методы обновлены под взаимодействие с Rainbow, FrameStack.

## График бейзлайна

3 запуска с сидами 1,2,3.

![График бейзлайна](baseline1.png)

![График сравнения](baseline.png)
