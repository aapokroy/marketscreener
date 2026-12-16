import { Slot } from '@radix-ui/react-slot'
import { cva, type VariantProps } from 'class-variance-authority'
import { clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'
import type { ComponentProps } from 'react'

const styles = cva(
  'inline-flex shrink-0 items-center justify-center whitespace-nowrap font-medium gap-2 rounded-md text-xs transition focus-visible:outline-2 focus-visible:outline-violet-400 disabled:opacity-40 disabled:pointer-events-none cursor-pointer [&_svg]:shrink-0 [&_svg]:size-4',
  {
    variants: {
      variant: {
        default: 'bg-[#7364ee] text-white hover:bg-[#897dff]',
        outline: 'bg-[#1a1e28] border border-[#303645] text-[#dfe2eb] hover:border-[#666a85]',
        ghost: 'text-[#a5acbd] hover:text-white hover:bg-[#262b36]',
        secondary: 'bg-[#312e54] text-[#beb7ff] hover:bg-[#3d3869]',
      },
      size: {
        default: 'h-9 px-3',
        sm: 'h-8 px-2.5',
        icon: 'size-8 p-0',
      },
    },
    defaultVariants: { variant: 'default', size: 'default' },
  },
)

type Props = ComponentProps<'button'> & VariantProps<typeof styles> & { asChild?: boolean }
export function Button({ className, variant, size, asChild, ...props }: Props) {
  const Comp = asChild ? Slot : 'button'
  return (
    <Comp data-slot="button" className={twMerge(clsx(styles({ variant, size }), className))} {...props} />
  )
}
