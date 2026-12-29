import { StructuredTool } from '@langchain/core/tools'
import { Context, h, Session } from 'koishi'
import { Config } from '..'
import { z } from 'zod'
import { ChatLunaToolRunnable } from 'koishi-plugin-chatluna/llm-core/platform/types'
import { CallbackManagerForToolRun } from '@langchain/core/callbacks/manager'
import {
    buildChainVariables,
    invokeChain,
    normalizeCommandName,
    resolvePreset,
    transformAndFormatMessage
} from '../utils'
import {
    getMessageContent,
    isMessageContentImageUrl,
    isMessageContentText
} from 'koishi-plugin-chatluna/utils/string'
import { MessageContent } from '@langchain/core/messages'

export function apply(ctx: Context, config: Config) {
    const toolCommands = config.commands.filter(
        (cmd) => cmd.enabled && cmd.registerAsTool
    )

    for (const command of toolCommands) {
        const normalizedName = normalizeCommandName(command.command)
        // 按指令独立维护冷却表：key 为群/会话 ID，value 为上次调用时间戳
        const cooldownMap = new Map<string, number>()

        ctx.effect(() =>
            ctx.chatluna.platform.registerTool(`action_${normalizedName}`, {
                createTool() {
                    return new ActionTool(ctx, command, cooldownMap)
                },
                selector(history) {
                    return true
                }
            })
        )
    }
}

class ActionTool extends StructuredTool {
    name: string
    description: string
    schema = z.object({
        message: z.string().describe('Koishi message element for the action')
    })

    ref?: Awaited<ReturnType<Context['chatluna_action_model']['getChain']>>

    constructor(
        private ctx: Context,
        private command: Config['commands'][0],
        private cooldownMap: Map<string, number>
    ) {
        super()
        this.name = normalizeCommandName(this.command.command)
        const baseDescription = this.command.description || 'Execute action'
        const formatHint =
            'Input must be Koishi message elements written as plain text. Follow the standard element schema each adapter implements even if behaviors differ, and remember Koishi only borrows HTML-like tags (<p>, <em>, <u>, <image>) without inheriting HTML semantics. Examples: plain text -> 欢迎 @用户名 入群！, mention -> 欢迎 <at id={userId}/> 入群！, image -> <img src="https://koishi.chat/logo.png"/>.'
        this.description = `${baseDescription}. ${formatHint}`
    }

    private async ensureChain() {
        if (!this.ref) {
            const preset = resolvePreset(
                this.ctx,
                this.command.promptType,
                this.command.prompt,
                this.command.preset
            )

            this.ref = await this.ctx.chatluna_action_model.getChain(
                this.command.command,
                this.command.model,
                preset,
                this.command.chatMode
            )
        }
        return this.ref.value
    }

    async _call(
        input: { message: string },
        runManager: CallbackManagerForToolRun,
        config: ChatLunaToolRunnable
    ) {
        const session = config.configurable.session
        const cooldownSec = this.command.toolCooldown ?? 0
        const scopeId =
            session.channelId || session.guildId || session.userId || 'global'
        const prevTimestamp = this.cooldownMap.get(scopeId)

        if (cooldownSec > 0) {
            const now = Date.now()
            const elapsed = (now - (prevTimestamp ?? 0)) / 1000
            if (elapsed < cooldownSec) {
                const remaining = Math.ceil(cooldownSec - elapsed)
                return `Tool is on cooldown for this channel. Please wait ${remaining} seconds before trying again, and naturally inform the user.`
            }
            // 先占位防并发连点，执行失败会在 catch 里回滚
            this.cooldownMap.set(scopeId, now)
        }

        try {
            const { humanMessage } = await transformAndFormatMessage(
                this.ctx,
                session,
                input.message,
                this.command.model,
                this.command.inputPrompt,
                {
                    useAtAvatar: this.command.useAtAvatar,
                    senderAvatarMode: this.command.senderAvatarMode
                }
            )

            const [chain, llm] = await this.ensureChain()

            const variables = buildChainVariables(this.ctx, session)
            const result = await invokeChain(
                chain,
                llm,
                humanMessage,
                variables,
                session
            )

            return await this.processResult(result.content, session)
        } catch (e) {
            // 执行失败则回滚冷却时间，避免白白消耗 CD
            if (cooldownSec > 0) {
                if (prevTimestamp !== undefined) {
                    this.cooldownMap.set(scopeId, prevTimestamp)
                } else {
                    this.cooldownMap.delete(scopeId)
                }
            }
            this.ctx.logger.error(e)
            return `Action execution failed: ${e.message}`
        }
    }

    private async processResult(
        content: MessageContent,
        session: Session
    ): Promise<string> {
        const sendQueue: h[] = []

        const extractImagesFromText = (text: string): string => {
            let result = text

            // 1. 抓 Markdown 图片（兼容 Base64 里夹换行符）
            result = result.replace(
                /!\[[^\]]*\]\((data:image\/[^)]+|https?:\/\/[^)\s]+)\)/g,
                (_, url: string) => {
                    sendQueue.push(h.image(url.replace(/\s+/g, '')))
                    return '[图片已发送]'
                }
            )

            // 2. 抓 HTML / Koishi 图片标签（<img src="..."> 或 <image url="...">）
            result = result.replace(
                /<(?:img|image)\b[^>]*?(?:src|url)=["'](data:image\/[^"']+|https?:\/\/[^"']+)["'][^>]*?\/?>/gi,
                (_, url: string) => {
                    sendQueue.push(h.image(url.replace(/\s+/g, '')))
                    return '[图片已发送]'
                }
            )

            // 3. 兜底抓裸奔的 data:image/...;base64,... 字符串
            result = result.replace(
                /data:image\/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+/g,
                (dataUri: string) => {
                    sendQueue.push(h.image(dataUri))
                    return '[图片已发送]'
                }
            )

            return result
        }

        const preview =
            typeof content === 'string'
                ? content.slice(0, 120)
                : JSON.stringify(content).slice(0, 120)
        this.ctx.logger.info(`[ActionTool] raw result preview: ${preview}`)

        let finalText = ''

        if (typeof content === 'string') {
            finalText = extractImagesFromText(content)
        } else if (Array.isArray(content)) {
            const results: string[] = []

            for (const part of content) {
                if (isMessageContentText(part)) {
                    results.push(extractImagesFromText(part.text))
                } else if (isMessageContentImageUrl(part)) {
                    const imageUrl =
                        typeof part.image_url === 'string'
                            ? part.image_url
                            : part.image_url.url

                    if (imageUrl) {
                        sendQueue.push(h.image(imageUrl))
                        results.push('[图片已发送]')
                    }
                }
            }

            finalText = results.join('\n\n')
        } else {
            finalText = extractImagesFromText(getMessageContent(content))
        }

        if (sendQueue.length > 0) {
            await session.send(sendQueue)
            this.ctx.logger.info(
                `[ActionTool] sent ${sendQueue.length} image(s) to session`
            )
        }

        return (
            finalText.trim() ||
            (sendQueue.length > 0
                ? 'Image generated and sent to the user successfully.'
                : 'Action completed.')
        )
    }
}
